"""Live-tunable gains for the visual-servo laws, as ROS 2 parameters.

This table declares the servo parameters. Earlier definitions remain in
git history. ROS 2 has no dynamic_reconfigure server, because node parameters
ARE the mechanism: rqt_reconfigure drives them directly, and declaring each one
with a ParameterDescriptor carrying its description and range gives back the
same sliders from one table instead of a .cfg plus a generated module.

    ros2 run rqt_reconfigure rqt_reconfigure
    ros2 param set /ibvs_node lambda 2.0
    ros2 param dump /ibvs_node

ONE table for every law, because the names already coincide (`lambda`,
`damping`, `pixel_tol`, ...). Each node declares only the parameters it uses
and seeds them with ITS OWN defaults -- IBVS 3.0, PBVS 0.8 -- so bringing a
second law up does not snap the first onto one gain.

APPLYING A GAIN CHANGE MID-MOTION IS NOT SAFE, which is why some of these are
BUFFERED rather than applied on receipt. See servo_tuner.ServoTuner.

See docs/migration/ROS2_PORT.md M-22.
"""
from visual_servo_core import cultivar
from rcl_interfaces.msg import (FloatingPointRange, IntegerRange,
                                ParameterDescriptor)

# (name, default, type, lo, hi, description)
PARAMS = (
    # ------------------------------------------------------------- Gains
    # BUFFERED: these scale the commanded velocity directly.
    ("lambda", 3.0, float, 0.01, 20.0,
     "Servo gain. IBVS default 3.0, PBVS 0.8. BUFFERED"),
    # Adaptive lambda parameters (Phase 4)
    ("lambda_0", 5.0, float, 0.1, 20.0,
     "Adaptive lambda: gain at zero error (high for fast final approach). BUFFERED"),
    ("lambda_inf", 1.0, float, 0.01, 10.0,
     "Adaptive lambda: gain at large error (low to avoid saturation). BUFFERED"),
    ("lambda_dot_0", 10.0, float, 0.1, 100.0,
     "Adaptive lambda: slope at zero error. BUFFERED"),
    ("lambda_adaptive", True, bool, False, True,
     "Enable adaptive lambda gain formula. BUFFERED"),
    ("lambda_pitch", 0.5, float, 0.01, 10.0,
     "PBVS only: tool-pitch gain. BUFFERED"),
    ("damping", 0.06, float, 0.0, 1.0,
     "Damped-pseudo-inverse damping k in J^T(JJ^T + k^2 I)^-1. BUFFERED"),
    ("step_frac", 0.4, float, 0.02, 5.0,
     "Adaptive gain cap: commanded image motion per frame, as a fraction of "
     "the fruit's own apparent radius"),

    # Feature-loss guard (Phase 4)
    ("feature_margin_px", 20.0, float, 5.0, 100.0,
     "Image margin (px) from edge where feature-loss guard activates"),
    ("feature_backoff_gain", 0.5, float, 0.1, 2.0,
     "Gain multiplier when feature near margin (0.5 = half speed)"),

    # Camera velocity saturation (Phase 4)
    ("camera_v_max_px_s", 200.0, float, 50.0, 500.0,
     "Max camera velocity in pixels/sec for saturation"),
    # readiness T2.2: both guards on; false restores the former (inert) law
    ("image_guards", True, bool, False, True,
     "Enable the feature-loss guard and the camera-velocity saturation"),

    # Joint-limit weighting (D-68, MATH_SPEC Eq. 15a/15b)
    ("joint_limit_zone_rad", 0.25, float, 0.0, 1.0,
     "Within this distance of (limit - joint_limit_margin_rad) a joint moving "
     "into its limit is faded out of the servo inverse; 0 = Eq. (15) unweighted"),

    # Singularity recovery (Phase 7)
    ("singularity_recovery_enabled", True, bool, False, True,
     "Enable null-space recovery motion when near-singular and target is stationary"),
    ("singularity_recovery_gain", 0.5, float, 0.05, 2.0,
     "Gain for singularity recovery null-space step"),
    ("singularity_recovery_max_step", 0.02, float, 0.001, 0.1,
     "Max joint step per update for singularity recovery, rad"),
    ("target_stationary_px_s", 2.0, float, 0.1, 20.0,
     "Target velocity threshold (px/s) below which target is considered stationary"),

    # ------------------------------------------------------------ Limits
    # ---------------------------------------------------------------- SPEED
    # RAISED IN PHASE 6, AT THE LAYER THAT WAS ACTUALLY BINDING.
    #
    # The URDF <limit velocity> is 1.5 rad/s on base_z/base_y/shoulder_y/
    # elbow_y and 2.0 on wrist_rot, and controllers_potato_arm.yaml imposes no
    # velocity limit at all -- JointGroupVelocityController carries only a
    # joint list. So neither of those was the constraint. This pair was.
    #
    # MEASURED before the change: max_joint_step 0.02 rad at the rate the law
    # ACTUALLY ran (2.2-2.6 Hz against a nominal 6 Hz; the development notes) is an
    # effective 0.048 rad/s, i.e. 3.2% of the URDF ceiling. max_joint_rate 0.4
    # was 8x above that and never bound.
    #
    # THE URDF IS DELIBERATELY NOT TOUCHED. Phase 6 says not to raise it beyond
    # what the real 5-DOF rig can do -- and the real rig's SPEED rating is not
    # recorded anywhere in this workspace. arm_ticks.py and the firmware's
    # SERVO_LIMITS give POSITION limits only; the URDF's velocity="1.5" carries
    # no source. Since the URDF was never the binding layer, raising it was
    # never necessary, and raising an unsourced number would be inventing a
    # hardware capability. source of the real speed limit: TODO-CITE (needs a
    # bench measurement, or the servo's datasheet s/60deg).
    #
    # 0.02 -> 0.05 rad/update, 0.4 -> 0.8 rad/s. At the measured 2.2-2.6 Hz the
    # step gives an effective 0.11-0.13 rad/s, still under 9% of the URDF
    # ceiling, so the raise cannot drive any joint past its declared travel
    # rate even if the frame rate recovers to its nominal 6 Hz (0.30 rad/s,
    # 20% of the ceiling).
    ("max_joint_rate", 0.8, float, 0.01, 5.0,
     "Per-joint velocity ceiling, rad/s. BUFFERED"),
    ("max_joint_step", 0.05, float, 0.001, 0.5,
     "Per-update joint ceiling, rad. BUFFERED"),

    # ------------------------------------------------------- Convergence
    ("pixel_tol", 6.0, float, 0.5, 60.0,
     "Converged when |e_u|,|e_v| below this, px"),
    ("radius_tol_px", 1.0, float, 0.1, 30.0,
     "Converged when |e_r| below this, px"),
    ("pos_tol_m", 0.004, float, 0.001, 0.100,
     "PBVS: position tolerance, m"),
    ("pitch_tol_rad", 0.08, float, 0.005, 1.0,
     "PBVS: tool-pitch tolerance, rad"),
    ("settle_ticks", 6, int, 1, 60,
     "Consecutive converged FRAMES required before declaring convergence"),

    # ------------------------------------------------------------ Target
    # The cultivar's d_eq/2 (readiness T1.6); this was a 0.020 literal.
    ("fruit_radius_m", cultivar.fruit_radius_m(), float, 0.004, 0.060,
     "Believed fruit radius, for the radius-based range estimate"),
    ("radius_bias_px", 0.95, float, -5.0, 5.0,
     "Sub-pixel silhouette loss added back before the radius is used"),
    ("pregrasp_jaw_dist_m", 0.065, float, 0.01, 0.30,
     "How far short of the fruit the JAW converges"),
    # readiness T3.1 (report H1): per-fruit radius held for the range hand-off.
    # min_frames: the median of n frames has sigma ~1.2533*4.9 %/sqrt(n) (4.9 %
    # = the report's single-frame projection, IX-B); n = 7 brings it to 2.3 %,
    # under half the 5 % that a 6 mm hand-off error is at 0.12 m.
    ("radius_hold", False, bool, False, True,
     "H1: estimate this fruit's radius from depth while valid, use it in (3)"),
    ("radius_hold_min_frames", 7, int, 1, 200,
     "H1: frames before the held radius replaces the prior"),
    ("radius_hold_min_aspect", 0.90, float, 0.5, 1.0,
     "H1: min bbox aspect for a calibration frame (bias <= (1-a)/2)"),
    # D-85: with the radius held, a clipped or partly hidden blob's size is
    # predicted from the held radius and the fruit's last clean position
    # instead of measured (a hidden cap makes the blob smaller, so (3) reads
    # the range LONG exactly when the jaw is closest).
    ("radius_predict", False, bool, False, True,
     "D-85: on a clipped/occluded blob use r = fx*R_hat/Z_pred, not the blob's size"),
    # readiness T3.2 (report H2): target-motion feed-forward, eq. (20).
    # min_hits 3: the CV filter's velocity rests on at least two frame
    # differences before it is fed forward (one difference is the raw noise).
    ("feedforward", False, bool, False, True,
     "H2: add the tracker's target image velocity (minus camera motion) to the law"),
    ("feedforward_min_hits", 3, int, 2, 50,
     "H2: track updates before its velocity is fed forward"),
    # readiness T3.6: hold a managed target through a short occlusion on its
    # prediction; the age limit is derived (ibvs_node._retention_max_age)
    ("target_retention", False, bool, False, True,
     "T3.6: servo on the predicted target pixel while it is briefly unseen"),

    # ---------------------------------------------------------- Tracking
    ("miss_tolerance", 3, int, 1, 40, "Servo-side coast frames"),
    ("k_v", 2.0, float, 0.0, 20.0, "Association gate: commanded-motion term"),
    ("k_r", 1.0, float, 0.0, 20.0, "Association gate: fruit-width term"),
    ("d0", 15.0, float, 0.0, 200.0, "Association gate: floor, px"),
    ("kf_meas_px", 3.0, float, 0.1, 50.0, "KF measurement noise, px"),
    ("kf_meas_r_px", 2.0, float, 0.1, 50.0, "KF radius measurement noise, px"),
    ("kf_accel_px_s2", 400.0, float, 1.0, 20000.0, "KF process noise, px/s^2"),
)

SPEC = {p[0]: p for p in PARAMS}

# Parameters whose change STEPS the commanded velocity. Held until the servo
# is idle -- see servo_tuner. The names are the ROS 2 ones; the ROS 1 cfg
# spelled the gain `lambda_` because `lambda` is a Python keyword and the cfg
# generated Python attributes. A ROS 2 parameter is a string, so the trailing
# underscore is gone.
BUFFERED = ("lambda", "lambda_0", "lambda_inf", "lambda_dot_0", "lambda_adaptive",
            "lambda_pitch", "damping", "max_joint_rate", "max_joint_step")

# parameter name -> the attribute each servo node already uses. Keeping the
# node's own attribute names means the control code below the tuner is
# untouched by the port.
ATTR = {
    "lambda": "lam",
    "lambda_0": "lam_0",
    "lambda_inf": "lam_inf",
    "lambda_dot_0": "lam_dot_0",
    "lambda_adaptive": "lam_adaptive",
    "lambda_pitch": "lam_pitch",
    "damping": "damping",
    "max_joint_rate": "max_rate",
    "max_joint_step": "max_step",
    "pixel_tol": "px_tol",
    "radius_tol_px": "r_tol",
    "pos_tol_m": "pos_tol",
    "pitch_tol_rad": "pitch_tol",
    "settle_ticks": "settle_ticks",
    "fruit_radius_m": "fruit_r",
    "radius_bias_px": "r_bias",
    "pregrasp_jaw_dist_m": "pregrasp_jaw",
    # readiness T2.2: these three were declared but never mapped, so the
    # guards they configure stayed None and never ran (defect #3)
    "feature_margin_px": "feature_margin_px",
    "feature_backoff_gain": "feature_backoff_gain",
    "camera_v_max_px_s": "camera_v_max_px_s",
    "image_guards": "image_guards",
    "radius_hold": "radius_hold",
    "radius_hold_min_frames": "radius_hold_min_frames",
    "radius_hold_min_aspect": "radius_hold_min_aspect",
    "radius_predict": "radius_predict",
    "feedforward": "feedforward",
    "feedforward_min_hits": "feedforward_min_hits",
    "target_retention": "target_retention",
    # D-68: Eq. (15b) limit-weighting zone
    "joint_limit_zone_rad": "joint_limit_zone",
}

# Parameters that live in the node's live-tuning dict (node.tune) instead of a
# plain attribute, because the tracker re-reads them per frame.
TUNE_KEYS = ("step_frac", "k_v", "k_r", "d0", "miss_tolerance",
             "kf_meas_px", "kf_meas_r_px", "kf_accel_px_s2")


def descriptor(name):
    """A ParameterDescriptor carrying the metadata the .cfg carried.

    The range is what turns a text box into a slider in rqt_reconfigure, and
    rclpy enforces it, so an out-of-range set is refused at the parameter layer
    rather than clipped somewhere inside a control law.
    """
    _n, _default, ptype, lo, hi, description = SPEC[name]
    d = ParameterDescriptor(description=description)
    if ptype is int and lo is not None:
        d.integer_range = [IntegerRange(from_value=int(lo), to_value=int(hi),
                                        step=1)]
    elif ptype is float and lo is not None:
        d.floating_point_range = [
            FloatingPointRange(from_value=float(lo), to_value=float(hi))]
    return d


def declare(node, names, overrides=None):
    """Declare the named parameters on `node`, honouring per-law defaults.

    `overrides` is how each law keeps its own tuned gain (IBVS lambda 3.0,
    PBVS 0.8) rather than all of them taking one number from this table.

    Some shared safety parameters are declared by the law before the tuner is
    constructed. ROS 2 rejects a second declaration of the same parameter, so
    preserve an existing declaration and only read its value here.
    """
    overrides = overrides or {}
    out = {}
    for name in names:
        _n, default, ptype, _lo, _hi, _d = SPEC[name]
        value = ptype(overrides.get(name, default))
        if not node.has_parameter(name):
            node.declare_parameter(name, value, descriptor(name))
        out[name] = ptype(node.get_parameter(name).value)
    return out
