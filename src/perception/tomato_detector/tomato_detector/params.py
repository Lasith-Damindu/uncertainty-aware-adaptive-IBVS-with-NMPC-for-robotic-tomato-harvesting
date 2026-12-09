"""The detector's live-tunable parameters, and their declaration in ROS 2.

This table declares the detector parameters. Earlier definitions remain in
git history. ROS 2 has
no such server, because node parameters ARE the mechanism -- rqt_reconfigure
in ROS 2 talks to a node's declared parameters directly. Declaring each one
with a ParameterDescriptor that carries its description and its range gives
back the same rqt experience, from one table instead of a .cfg plus a
generated Python module.

    ros2 run rqt_reconfigure rqt_reconfigure          # sliders, as before
    ros2 param set /tomato_detector v_lo 30           # or one value
    ros2 param dump /tomato_detector                  # or the whole tune

Every constant that used to be a literal in the detector or in blob_gate is
here. Nothing in the detection path reads a magic number.

NOTE ON YOLO, carried over from the ROS 1 cfg. The brief asked for YOLO
conf/NMS sliders. There is no YOLO in this pipeline: this detector is an HSV
blob segmenter, and the YOLO detector (potato_detector_node) is the HARDWARE
potato detector and is not started by any simulation launch. Sliders for it
here would be controls that silently do nothing, so they are deliberately
absent. If the sim ever gains a learned detector, add a Yolo group at the
bottom.

See docs/migration/ROS2_PORT.md M-08.
"""
from rcl_interfaces.msg import (FloatingPointRange, IntegerRange,
                                ParameterDescriptor)

# (name, default, type, lo, hi, description)
# Order is the ROS 1 cfg's group order, and the group names are kept in the
# comments so a reader can move between the two documents.
PARAMS = (
    # ---------------------------------------------------------------- Mask
    # Ripe red wraps hue 0 in OpenCV's 0..180 scale, so the test is an OR of
    # the two ends. Keeping them as two independent bands (rather than one
    # "hue_low / hue_high" pair) is what lets the wrap be tuned honestly.
    ("h1_lo", 0, int, 0, 179, "Red band 1 hue low"),
    ("h1_hi", 12, int, 0, 179, "Red band 1 hue high"),
    ("h2_lo", 168, int, 0, 179, "Red band 2 hue low"),
    ("h2_hi", 179, int, 0, 179, "Red band 2 hue high"),
    ("s_lo", 110, int, 0, 255, "Saturation low"),
    ("v_lo", 25, int, 0, 255,
     "Value low. 25 not 40: a lit sphere's shaded lower rim falls near "
     "ambient and 40 truncates the silhouette, biasing radius small"),
    ("v_hi", 255, int, 0, 255, "Value high"),
    ("min_blob_px", 60, int, 4, 5000, "Smallest connected component kept"),

    # ---------------------------------------------------------- Morphology
    # NEW CAPABILITY, not exposure of an existing knob: the detector had no
    # morphology stage at all, which is one reason a specular highlight could
    # punch a hole in a fruit and drop r_meas.
    ("morph_close_px", 5, int, 0, 31,
     "MORPH_CLOSE kernel, odd, 0 disables. Seals highlight speckle"),
    ("morph_open_px", 0, int, 0, 31,
     "MORPH_OPEN kernel, odd, 0 disables. Removes isolated specks"),
    ("fill_holes", True, bool, None, None,
     "Re-fill each contour solid, so an interior highlight cannot shrink the "
     "measured area"),

    # ------------------------------------------------------------ Geometry
    ("fruit_radius_m", 0.020, float, 0.004, 0.060,
     "BELIEVED fruit radius. Only used by GATE_N and by r_exp; the "
     "plantation scene's fruit span 10.8..23.0 mm so no single value is "
     "correct there"),
    ("radius_method", 1, int, 0, 2,
     "0 = sqrt(area/pi) (legacy)  1 = minEnclosingCircle  "
     "2 = median contour distance"),
    ("depth_is_surface", True, bool, None, None,
     "Depth samples the near FACE; add R to reach the centre"),
    ("z_min_m", 0.05, float, 0.01, 1.0, "Reject depth below this"),
    ("z_max_m", 3.0, float, 0.1, 10.0, "Reject depth above this"),
    ("depth_spread_m", 0.060, float, 0.005, 0.400,
     "Depth span one fruit's own surface may cover"),
    ("depth_min_frac", 0.15, float, 0.01, 1.0,
     "Fraction of samples a depth window must hold to count"),
    ("depth_min_count", 5, int, 1, 200,
     "Absolute sample floor for a depth window"),

    # -------------------------------------------------------------- Gating
    ("gate_mode", 1, int, 0, 1,
     "0 = n vs scalar size prior (legacy)   "
     "1 = measured physical radius vs a physical range (scale-free)"),
    ("n_hi", 0.40, float, 0.02, 3.0,
     "GATE_N: n needed to ACQUIRE (Schmitt upper)"),
    ("n_lo", 0.28, float, 0.02, 3.0,
     "GATE_N: n below which an accepted track RELEASES (Schmitt lower)"),
    ("r_obs_min_m", 0.008, float, 0.001, 0.050,
     "GATE_RADIUS: smallest believable fruit radius"),
    ("r_obs_max_m", 0.032, float, 0.005, 0.100,
     "GATE_RADIUS: largest believable fruit radius"),
    ("r_obs_hyst_m", 0.003, float, 0.0, 0.020,
     "GATE_RADIUS: how far outside the window an ACCEPTED track may stray "
     "before releasing"),
    ("n_cluster", 1.5, float, 0.5, 6.0,
     "n above which a mis-shapen blob is treated as merged fruit"),
    ("solidity_min", 0.90, float, 0.0, 1.0, "Below this, shape says 'multi'"),
    ("circularity_min", 0.85, float, 0.0, 1.0, "Below this, shape says 'multi'"),
    ("shape_veto", False, bool, None, None,
     "Let solidity/circularity veto acceptance outright. OFF by default: "
     "leaf occlusion legitimately lowers both, and vetoing on them re-creates "
     "the flap"),

    # ----------------------------------------------------------- Stability
    ("ema_alpha_r", 0.45, float, 0.02, 1.0,
     "EMA on r_meas. n = (r/r_exp)^2, so radius noise is SQUARED into n -- "
     "this slider is worth double what it looks like. 1.0 disables"),
    ("ema_alpha_z", 0.35, float, 0.02, 1.0, "EMA on Z. 1.0 disables"),
    ("use_median", True, bool, None, None,
     "Median-of-5 before the EMA: kills single-frame spikes that an EMA only "
     "smears"),
    ("vote_window", 5, int, 1, 31, "M in the N-of-M vote"),
    ("vote_needed", 3, int, 1, 31, "N to ACQUIRE"),
    ("vote_drop", 2, int, 0, 31,
     "Fall below this many passing votes to RELEASE. Keep < vote_needed or "
     "the vote has no hysteresis of its own"),
    ("confirm_hits", 2, int, 1, 20,
     "Frames a new track must be seen before it may be accepted"),
    ("max_misses", 6, int, 1, 60,
     "Consecutive unseen frames before a track is retired. A miss does NOT "
     "vote against; this is the only thing that deletes a track"),
    ("assoc_radius_px", 45.0, float, 2.0, 400.0,
     "Greedy nearest-neighbour association ceiling"),
    # v6 step 1 (user decision 2026-10-28): keep a fruit's ID through arm
    # motion. pick_place lost visible targets because the eye-in-hand camera
    # moved them past assoc_radius_px and they came back under a new ID.
    ("ego_motion", True, bool, None, None,
     "Predict each track's pixel from its 3D point and the camera's own TF "
     "motion, retain it longer while the camera moves or it is out of view, "
     "and re-associate a reappearing fruit by 3D position, size and hue. "
     "False restores pixel-only association"),
    ("max_misses_moving", 30, int, 1, 600,
     "Unseen frames before retirement while the camera moves or the track's "
     "predicted pixel is out of view (ego_motion)"),
    ("reassoc_radius_m", 0.02, float, 0.0, 0.2,
     "3D gate for giving a reappearing fruit its old ID (ego_motion)"),
    ("reassoc_size_tol", 0.3, float, 0.0, 2.0,
     "Re-association size gate: |dR_obs| / R_obs (ego_motion)"),
    ("reassoc_hue_tol", 12.0, float, 0.0, 90.0,
     "Re-association hue gate, OpenCV hue units, circular (ego_motion)"),
    ("reassoc_memory_s", 300.0, float, 0.0, 3600.0,
     "How long (sim s) a retired track can still be re-associated"),
    ("moving_eps_m", 0.002, float, 0.0, 0.1,
     "Camera translation between frames that counts as moving"),
    ("moving_eps_rad", 0.01, float, 0.0, 1.0,
     "Camera rotation between frames that counts as moving"),

    # -------------------------------------------------------------- Output
    ("publish_debug_image", True, bool, None, None,
     "Annotated overlay. Only rendered when someone subscribes"),
    ("debug_image_rate_hz", 2.0, float, 0.1, 30.0,
     "Cap on the annotated overlay. Keep low: the detector already costs "
     "~0.8 of a core"),
    ("log_summary_period_s", 1.0, float, 0.1, 60.0,
     "Throttled one-line summary at INFO"),
)

TUNABLE_NAMES = tuple(p[0] for p in PARAMS)
DEFAULTS = {p[0]: p[1] for p in PARAMS}
CASTS = {p[0]: p[2] for p in PARAMS}


def descriptor(name, ptype, lo, hi, description):
    """A ParameterDescriptor carrying the same metadata the .cfg carried.

    The range is what turns a text box into a slider in rqt_reconfigure, and
    it is also enforced by rclpy, so an out-of-range set is refused at the
    parameter layer rather than silently clipped inside the detector.
    """
    d = ParameterDescriptor(description=description)
    if ptype is int and lo is not None:
        d.integer_range = [IntegerRange(from_value=int(lo), to_value=int(hi),
                                        step=1)]
    elif ptype is float and lo is not None:
        d.floating_point_range = [
            FloatingPointRange(from_value=float(lo), to_value=float(hi))]
    return d


def declare_all(node, overrides=None):
    """Declare every tunable on `node`, honouring a saved preset.

    `overrides` is the tuned preset (see the detector's _load_tuned). Applying
    it as the DECLARED DEFAULT is the ROS 2 equivalent of the ROS 1 trick of
    pushing the preset onto the parameter server before the reconfigure server
    started: the preset becomes the node's initial state, rather than an
    immediate override of it that logs a spurious 'reconfigured' line on every
    launch.
    """
    overrides = overrides or {}
    for name, default, ptype, lo, hi, description in PARAMS:
        value = overrides.get(name, default)
        try:
            value = ptype(value)
        except (TypeError, ValueError):
            node.get_logger().warn(
                "detector: preset value %r for %s is not %s; using the "
                "default %r" % (value, name, ptype.__name__, default))
            value = default
        node.declare_parameter(name, value,
                               descriptor(name, ptype, lo, hi, description))
