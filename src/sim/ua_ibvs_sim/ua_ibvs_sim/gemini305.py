"""The Orbbec Gemini 305, derived from its one spec file.

    from ua_ibvs_sim import gemini305 as G305
    spec = G305.load()
    geo = G305.sim_geometry(spec)          # width, height, hfov, fx, cx, cy, clips
    G305.disparity_range_px(spec, geo)     # SGBM numDisparities
    G305.depth_noise_model(spec)           # (sigma0_m, k_quad)

No ROS import at module level, so launch files, nodes and bare-checkout tests
share it. The numbers live in potato_arm_description/config/gemini305.yaml;
this module only DERIVES (the development notes "Derive, never copy"). See D-55.

WHAT THE DEVICE IS. Passive stereo with two global-shutter COLOUR imagers and
no projector. The colour stream is the left imager and depth is registered to
it, so the simulated topology is:

    left  imager   rgbd_camera   colour + ground-truth depth, one render
    right imager   camera        rendered only with stereo:=true
    depth          stereo_image_proc SGBM on (left, right), stereo:=true;
                   otherwise the render's own depth through depth_perturb
"""
import math
import os

import yaml

SPEC_ENV = "GEMINI305_SPEC"


def spec_candidates():
    """Where gemini305.yaml may be, most authoritative first: the env override,
    the INSTALLED potato_arm_description share, then the source tree."""
    out = []
    env = os.environ.get(SPEC_ENV)
    if env:
        out.append(env)
    try:
        from ament_index_python.packages import get_package_share_directory
        out.append(os.path.join(
            get_package_share_directory("potato_arm_description"),
            "config", "gemini305.yaml"))
    except Exception:                                    # noqa: BLE001
        pass
    # .../sim/ua_ibvs_sim/ua_ibvs_sim/gemini305.py -> .../sim/potato_arm_description
    here = os.path.dirname(os.path.abspath(__file__))
    out.append(os.path.normpath(os.path.join(
        here, "..", "..", "potato_arm_description", "config", "gemini305.yaml")))
    return out


def spec_path():
    tried = spec_candidates()
    for cand in tried:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        "gemini305.yaml not found. Tried, in order: %s. Set %s or source the "
        "workspace's install/setup.bash." % (", ".join(tried), SPEC_ENV))


def load(path=None):
    """The `gemini305:` block. Raises rather than guessing a camera."""
    with open(path or spec_path()) as fh:
        return yaml.safe_load(fh)["gemini305"]


def sim_geometry(spec, width=None, height=None):
    """Renderer geometry and the pinhole intrinsics it implies.

    The simulated imagers are the COLOUR imagers, so the colour HFOV is the
    one rendered. fx = (w/2)/tan(hfov/2), cx = w/2, cy = h/2 is the projection
    Fortress applies (MEASURED on the camera this replaced: 350.11 at
    640 px / 1.481 rad, matching this formula to the printed digit).
    """
    sim = spec["sim"]
    w = int(width or sim["width"])
    h = int(height or sim["height"])
    hfov = math.radians(float(spec["color"]["hfov_deg"]))
    fx = (w / 2.0) / math.tan(hfov / 2.0)
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * h / w)
    near = (float(sim["near_clip_fraction_of_min_range"])
            * float(spec["range"]["operating_min_m"]))
    return dict(width=w, height=h, hfov_rad=hfov, vfov_rad=vfov,
                fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0,
                near_clip_m=near, far_clip_m=float(sim["far_clip_m"]),
                baseline_m=float(spec["baseline_m"]),
                min_range_m=float(spec["range"]["operating_min_m"]),
                max_range_m=float(spec["range"]["operating_max_m"]))


def disparity_px(z_m, fx, baseline_m):
    """d = fx * B / Z, the disparity of a point at range Z."""
    return float(fx) * float(baseline_m) / float(z_m)


def disparity_range_px(spec, geo=None, multiple=16):
    """SGBM numDisparities that reaches the OPERATING minimum range.

    OpenCV requires a multiple of 16, so this rounds UP: rounding down would
    silently move the floor further away than the device's 4 cm.
    """
    geo = geo or sim_geometry(spec)
    d_max = disparity_px(geo["min_range_m"], geo["fx"], geo["baseline_m"])
    return int(math.ceil(d_max / multiple) * multiple)


def depth_noise_model(spec):
    """(sigma0_m, k_quad) for depth_perturb's sigma_Z = sigma0 + k_quad * Z^2.

    Stereo range error from a constant disparity error is quadratic in range,
    sigma_Z = Z^2 * sigma_d / (f * B), with no constant term. The published
    precision point "rel_error at at_range_m" fixes the whole curve:
        k_quad = rel_error / at_range_m,   sigma0 = 0.
    For the Gemini 305 that is 0.01 / 0.5 = 0.02 m^-1, which gives 5.0 mm at
    0.5 m (the <=1 % spec) and 0.45 mm at 0.15 m (the "sub-millimetre at
    15 cm" claim) from ONE number. It is expressed at the DEVICE's resolution:
    the simulator renders at half of it for budget, which is not a property of
    the camera and must not inflate its noise.
    """
    p = spec["precision"]
    return 0.0, float(p["rel_error"]) / float(p["at_range_m"])


def resolve_noise_value(value, derived, name):
    """A sim_params depth_noise entry: a number overrides, `sensor` derives."""
    if isinstance(value, str):
        if value.strip().lower() != "sensor":
            raise ValueError("depth_noise.%s = %r: expected a number or "
                             "'sensor'" % (name, value))
        return float(derived), "derived from gemini305.yaml"
    return float(value), "set in sim_params"


def stereo_enabled(value, spec=None):
    """Resolve a launch `stereo` argument: empty = gemini305.yaml's default."""
    v = str(value).strip().lower()
    if v == "":
        return bool((spec or load())["sim"]["stereo_default"])
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    raise ValueError("stereo:=%r: expected true, false or empty" % value)


def depth_perturb_params(stereo):
    """Which depth stream feeds depth_perturb (and so every controller).

    ONE mapping, used by every launch that starts depth_perturb, so no launch
    can wire the controller to the ground truth by accident. See D-55 and
    depth_perturb's header.
    """
    if stereo:
        return {"depth_source": "stereo",
                "input_depth_topic": "/gemini305/stereo/depth/image_raw",
                "input_info_topic": "/gemini305/stereo/depth/camera_info"}
    return {"depth_source": "render",
            "input_depth_topic": "/gemini305/depth_gt/image_raw",
            "input_info_topic": "/gemini305/depth_gt/camera_info"}
