"""Load config/residual_rl.yaml, and hash it.

Two rules from the development notes meet here.

"No magic numbers in source": every constant the training run and the live
node depend on comes from the YAML, so a reviewer can diff two runs by
diffing two files rather than two git trees.

"Reproducibility": the sha256 of the exact bytes that were loaded goes into
every checkpoint and every result file. A checkpoint whose config hash does
not match the config on disk is reported as a mismatch and is NOT loaded
silently -- a policy trained against one set of limits and deployed against
another is the failure this guards.
"""

import copy
import hashlib
import os
import sys

import yaml

def _default_config_path():
    """config/residual_rl.yaml, whether installed or run from the tree.

    An installed ament_python package has its data files under
    share/<pkg>/config, not beside the module, so the installed location is
    tried first and the source tree is the fallback. Both are reported in the
    error rather than a bare "file not found": which of the two a run picked up
    is exactly the sort of thing that silently invalidates a training result.
    """
    candidates = []
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(
            get_package_share_directory("ua_ibvs_rl"), "config",
            "residual_rl.yaml"))
    except Exception:                                    # noqa: BLE001
        pass
    # .../ua_ibvs_rl/ua_ibvs_rl/config.py -> .../ua_ibvs_rl/config/...
    candidates.append(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config", "residual_rl.yaml"))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[-1]


DEFAULT_CONFIG_PATH = _default_config_path()

CONFIG_PATH = os.environ.get("UA_IBVS_RL_CONFIG", DEFAULT_CONFIG_PATH)


class ConfigError(ValueError):
    pass


def bootstrap_source_path():
    """Make the sibling workspace packages importable from a source checkout.

    Under colcon, `install/setup.bash` already puts `visual_servo_core` and
    `potato_arm_kinematics` on PYTHONPATH. Run a script straight out of the
    tree -- which is what a reviewer re-running a training run will do -- and
    they are not there, and the failure is an ImportError three modules deep.

    This function only ever adds directories inside THIS workspace's src/, so
    it cannot reach across to another workspace on the machine. If a node
    reports a type-support mismatch, the cause is a sourced setup.bash from a
    different workspace, not this.
    """
    here = os.path.dirname(os.path.abspath(__file__))   # .../ua_ibvs_rl/ua_ibvs_rl
    pkg = os.path.dirname(here)                         # .../ua_ibvs_rl
    role = os.path.dirname(pkg)                         # .../src/learning
    src_root = os.path.dirname(role)                    # .../src
    added = []
    # (role directory, package name) under the pipeline-role layout.
    for role_dir, name in (("learning", "ua_ibvs_rl"),
                           ("common", "visual_servo_core"),
                           ("common", "potato_arm_kinematics")):
        p = os.path.join(src_root, role_dir, name)
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    return added


def load(path=None):
    """(cfg_dict, sha256_hex) for the config file.

    The hash is of the raw bytes, not of the parsed dict: two YAML files that
    parse the same but read differently are still two different files, and it
    is the file a human will be asked to look at.
    """
    path = CONFIG_PATH if path is None else path
    with open(path, "rb") as fh:
        raw = fh.read()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    _resolve_sensor(cfg)
    _resolve_cultivar(cfg)
    _validate(cfg, path)
    return cfg, digest


def _resolve_cultivar(cfg):
    """Fill the fruit-size prior from the cultivar (readiness T1.6).

    base.ibvs.fruit_radius_m: cultivar  -> visual_servo_core.cultivar (d_eq/2),
    the same value the servo, the detector and the uncertainty estimator use.
    randomise.fruit_radius_rel: [lo, hi] -> randomise.fruit_radius_m =
    [lo*R, hi*R]: the TRUE radius is spread around the prior by the same
    relative amounts as before (0.016/0.020 and 0.026/0.020, when the prior
    was a 0.020 literal). Written into cfg, like _resolve_sensor's values.
    """
    ib = cfg.get("base", {}).get("ibvs", {})
    rnd = cfg.get("randomise", {})
    if ib.get("fruit_radius_m") != "cultivar" and "fruit_radius_rel" not in rnd:
        return
    bootstrap_source_path()
    from visual_servo_core import cultivar
    R = cultivar.fruit_radius_m()
    if ib.get("fruit_radius_m") == "cultivar":
        ib["fruit_radius_m"] = R
    if "fruit_radius_rel" in rnd:
        lo, hi = rnd.pop("fruit_radius_rel")
        rnd["fruit_radius_m"] = [lo * R, hi * R]


def _resolve_sensor(cfg):
    """Fill every `sensor` value from the camera's one spec file (D-55).

    The training env's image geometry and stereo floor describe the CAMERA,
    so they are derived from potato_arm_description/config/gemini305.yaml, the
    same file the simulated camera is built from, with the same pinhole
    relation the renderer applies: fx = fy = (w/2)/tan(hfov/2), cx = w/2,
    cy = h/2. A number in residual_rl.yaml still overrides, so an ablation can
    pin one. The derived values are written into cfg (and therefore into every
    checkpoint's recorded config); the file hash stays the hash of the file.
    """
    import math
    im, lim = cfg.get("image", {}), cfg.get("limits", {})
    wanted = [k for k in ("width", "height", "fx", "fy", "cx", "cy")
              if im.get(k) == "sensor"]
    if not wanted and lim.get("stereo_floor_m") != "sensor":
        return
    bootstrap_source_path()
    from visual_servo_core.vs_common import load_camera_spec
    cam = load_camera_spec()
    w = int(cam["sim"]["width"]) if im.get("width") == "sensor" else int(im["width"])
    h = int(cam["sim"]["height"]) if im.get("height") == "sensor" else int(im["height"])
    fx = (w / 2.0) / math.tan(math.radians(float(cam["color"]["hfov_deg"])) / 2.0)
    derived = {"width": w, "height": h, "fx": fx, "fy": fx,
               "cx": w / 2.0, "cy": h / 2.0}
    for k in wanted:
        im[k] = derived[k]
    if lim.get("stereo_floor_m") == "sensor":
        lim["stereo_floor_m"] = float(cam["range"]["operating_min_m"])


def _validate(cfg, path):
    """Fail loudly on a config that would produce a silently wrong run."""
    required = ["base", "residual", "limits", "image", "episode",
                "randomise", "reward", "sac", "train"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ConfigError("%s is missing top-level sections %s"
                          % (path, ", ".join(missing)))

    kind = cfg["base"].get("kind")
    if kind not in ("ibvs", "nmpc"):
        raise ConfigError("base.kind is %r; expected 'ibvs' or 'nmpc'" % (kind,))

    frac = float(cfg["residual"]["u_res_frac"])
    if not 0.0 <= frac <= 1.0:
        raise ConfigError(
            "residual.u_res_frac = %.3f is outside [0, 1]. Above 1.0 the "
            "residual can command more than the rig's own joint-rate ceiling "
            "on its own, which makes 'residual' the wrong word for it and "
            "invalidates the H13 saturation test." % frac)

    lo, hi = cfg["limits"]["dt_clamp_s"]
    if not 0.0 < lo < hi:
        raise ConfigError("limits.dt_clamp_s = %r is not a valid interval"
                          % (cfg["limits"]["dt_clamp_s"],))

    for name in ("pixel_noise_px", "radius_noise_px", "depth_sigma_m",
                 "dropout_prob", "dt_s", "fruit_radius_m",
                 "fruit_drift_m_per_s"):
        rng = cfg["randomise"][name]
        if len(rng) != 2 or rng[0] > rng[1]:
            raise ConfigError("randomise.%s = %r is not a [lo, hi] range"
                              % (name, rng))


def deep_copy(cfg):
    return copy.deepcopy(cfg)


def image_matrix(cfg):
    """The 3x3 K the TRAINING environment renders with.

    The live node takes K from `camera_info` and never from this file (D-01).
    This exists because the analytic environment has no camera_info to take it
    from -- it IS the renderer -- and a training run has to record which
    intrinsics it assumed.
    """
    import numpy as np
    im = cfg["image"]
    return np.array([[float(im["fx"]), 0.0, float(im["cx"])],
                     [0.0, float(im["fy"]), float(im["cy"])],
                     [0.0, 0.0, 1.0]])


def git_sha(start=None):
    """Short git SHA of the workspace, or 'unknown' outside a checkout.

    Never raises: a training run that dies because it could not find git would
    be a worse outcome than a result file that says 'unknown'. But it does say
    'unknown' rather than inventing something, because a fabricated SHA in a
    results table is exactly the class of number this project forbids.
    """
    import subprocess
    start = start or os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.check_output(
            ["git", "-C", start, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.STDOUT)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"
