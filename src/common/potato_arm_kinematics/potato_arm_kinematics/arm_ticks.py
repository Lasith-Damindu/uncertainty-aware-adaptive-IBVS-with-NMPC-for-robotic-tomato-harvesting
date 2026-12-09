"""Single source of truth for joint-angle <-> PCA9685 tick conversion.

ROS port of Implementation Video/src-python codes/src/arm_ticks.py, kept
byte-for-byte identical in its math. potato_arm_control's ESP32 bridge node
imports this, so a calibration change here is the same change the original
non-ROS scripts (arm_move_test.py, mod_ful.py, potato_vs_grab.py,
arm_monitor.py) need -- keep the two copies in sync by hand, the way the
original module's docstring already asks for between Python and MATLAB.

===========================================================================
THE SILENT-CLAMP TRAP -- why check_ticks() exists
===========================================================================
pick_and_place_server.ino clamps every tick to that JOINT's own safe range
(TICK_RANGES below, one per joint -- NOT one blanket range for all six) and
then replies "200 OK" regardless. A joint driven out of range therefore
stops following the controller with NO error visible to the host: the HTTP
call succeeds, the log looks clean, and the arm quietly does the wrong
thing.

So range-check on the HOST, before sending. check_ticks() does that, and
potato_arm_control republishes the firmware's own clamp counters (from
GET /status) as potato_arm_msgs/ArmStatus so RViz/rqt can see it too.

===========================================================================
WHY THE WRIST MAP HAS TWO MODES  (mode="servo" vs mode="legacy")
===========================================================================
q4 ("elbow_x" in ik_p.py, "elbow_y" on the wire) is a PURE ORIENTATION
joint: the 0.130 m link translation happens BEFORE that rotation, so the
end-effector frame sits exactly on the joint -- column 4 of the linear
Jacobian is identically zero. Despite the name it is functionally the WRIST
PITCH.

  mode="servo"  (default) -- drive the wrist from q4, the angle the
                controller actually asked for.
  mode="legacy" -- bit-exact reproduction of the old calculate_alpha
                gripper-levelling convention, for open-loop pick-and-place
                that was tuned around it.

>> BENCH-VERIFY WRIST_CENTRE_TICK BEFORE TRUSTING mode="servo".
>> 350 assumes the wrist servo's mechanical zero is at mid-travel. Park the
>> arm, run channel_sweep.ino with the horn detached, find the tick that
>> puts the wrist level, and set it to that. If the wrist turns the wrong
>> way, flip the sign of WRIST_TICKS_PER_DEG.

===========================================================================
THE HARDCODED MAP IS A HAND FIT, NOT A MEASUREMENT -- CALIBRATE IT
===========================================================================
rad_to_pwm()'s constants below came over from the original scripts and were
never measured against the physical joints. They are demonstrably not right
for this arm: run them backwards on robot_arm_controller.ino's own
ArmPositions::Home ([260, 100, 120, 480, ...]), a pose the firmware drives to
on EVERY boot, and base_y comes out at -180 deg -- which points the first
link straight BACKWARDS over the base, and is outside even arm_kin's own
-135 deg bound for that joint. That is why the RViz model does not look like
the real arm.

So the map is now data driven. If a calibration file exists it wins;
otherwise the historical hand-fit constants are used unchanged, so nothing
silently changes underneath the original scripts. Measure yours with:

    Hardware calibration driver is not included in this ROS 2 workspace.

which writes potato_arm_control/config/joint_calibration.yaml. A negative
slope there is exactly how a joint that "moves the wrong way" gets fixed --
you do not edit any code for it.
"""
import math
import os

import numpy as np

import yaml

# ---------------------------------------------------------------------------
# Measured tick = SLOPE * degrees + INTERCEPT, per joint. Populated from
# joint_calibration.yaml by load_calibration(); empty means "use the
# historical hand-fit rad_to_pwm() branches below".
# ---------------------------------------------------------------------------
CALIBRATION = {}

DEFAULT_CALIBRATION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "potato_arm_control", "config", "joint_calibration.yaml")

_MOTOR_BY_NAME = {"base_z": 0, "base_y": 1, "shoulder_y": 2, "elbow_y": 3}


def load_calibration(path=None, quiet=False):
    """Load a measured tick<->angle map. Returns the dict that is now in use.

    Missing file is not an error: the hand-fit constants stay in force and
    the caller is told so. That keeps an uncalibrated rig working exactly as
    it did before instead of failing to start.
    """
    global CALIBRATION
    path = os.path.normpath(path or DEFAULT_CALIBRATION_PATH)
    if not os.path.isfile(path):
        if not quiet:
            print("arm_ticks: no calibration at %s -- using the historical "
                  "hand-fit map. Measure it with calibrate_joint_node.py." % path)
        CALIBRATION = {}
        return CALIBRATION

    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    joints = data.get("joints", {})
    out = {}
    for name, entry in joints.items():
        if "slope_tick_per_deg" not in entry or "intercept_tick" not in entry:
            continue
        out[name] = (float(entry["slope_tick_per_deg"]), float(entry["intercept_tick"]))
    CALIBRATION = out
    if not quiet:
        print("arm_ticks: loaded measured calibration for %s from %s"
              % (sorted(out), path))
    return CALIBRATION

# Per-joint safe tick ranges. Must match the RANGE_* constants in
# pick_and_place_server.ino exactly -- these are NOT a generic guess, they
# are the real, bench-verified limits from
# esp32_firmware/robot_arm_controller/robot_arm_controller.ino's
# SERVO_LIMITS array (this arm's earlier working firmware, exercised
# through real pick/place/sort cycles on this exact hardware). A single
# blanket range across all joints is unsafe here: shoulder_y and elbow_y's
# real safe windows are narrower than a wide blanket range would allow at
# the extremes.
TICK_RANGES = {
    "base_z":     (-10, 500),
    "base_y":     (100, 400),
    "shoulder_y": (120, 400),
    "elbow_y":    (120, 540),
    "wrist_rot":  (120, 400),
}
GRIPPER_TICK_RANGE = (200, 310)

# Back-compat fallback for any caller still passing tick_min/tick_max
# positionally into check_ticks() -- unused when a joint name has a
# per-joint entry in TICK_RANGES above.
TICK_MIN = 100
TICK_MAX = 600

# Wrist-pitch (elbow_y servo) calibration for mode="servo".
WRIST_CENTRE_TICK = 350.0       # tick at q4 = 0  <-- bench-verify
WRIST_TICKS_PER_DEG = 400.0 / 180.0   # 2.2222 tick/deg, same gearing as legacy

# wrist_rot (the roll servo, separate PCA9685 channel from the wrist pitch).
WRIST_ROT_NEUTRAL_TICK = 250
WRIST_ROT_TICKS_PER_DEG = 400.0 / 180.0

# Gripper open/close ticks. Telemetry-only here (potato_arm_control sends
# grasp=true/false and the FIRMWARE decides the real tick from its own
# GRIPPER_OPEN_TICK/GRIPPER_CLOSE_TICK) -- these must still match
# pick_and_place_server.ino's values or ArmStatus.gripper_written_tick will
# report the wrong number. Verified via robot_arm_controller.ino's actual
# working gripper ticks (channel 5, real safe range 200-310).
GRIPPER_OPEN_TICK = 200
GRIPPER_CLOSE_TICK = 300

JOINT_NAMES = ("base_z", "base_y", "shoulder_y", "elbow_y")


_NAME_BY_MOTOR = {0: "base_z", 1: "base_y", 2: "shoulder_y", 3: "elbow_y"}


def rad_to_pwm(rads, motor):
    """Joint angle (rad) -> PCA9685 tick, per-motor calibration.

    A measured calibration (load_calibration()) takes precedence over the
    historical hand-fit branches below.
    """
    entry = CALIBRATION.get(_NAME_BY_MOTOR.get(motor))
    if entry is not None:
        slope, intercept = entry
        return slope * math.degrees(rads) + intercept

    if motor == 0:
        return 260 + math.degrees(rads) * (440 - 60) / 180
    if motor == 1:
        return 400 - (abs(math.degrees(rads)) * (400 - 100) / 180)
    if motor == 2:
        return (180 - math.degrees(rads)) * (400 - 100) / 180 + 100
    if motor == 3:
        return 470 - ((math.degrees(rads) - 90) * (500 - 100) / 180)
    raise ValueError("motor must be 0..3, got %r" % (motor,))


def pwm_to_rad(tick, motor):
    """Inverse of rad_to_pwm -- used to show what angle a tick reported by
    the firmware corresponds to.

    motor 1 (base_y) is genuinely ambiguous: rad_to_pwm takes abs() of the
    angle, so the sign is lost on the wire. base_x's bounds in ik_p.py are
    (-3*pi/4, 0), so the negative branch is the only physical one and that
    is what we return. A MEASURED calibration does not have this problem --
    it is a signed straight line and inverts exactly.
    """
    entry = CALIBRATION.get(_NAME_BY_MOTOR.get(motor))
    if entry is not None:
        slope, intercept = entry
        if slope == 0:
            raise ValueError("calibration slope for motor %r is zero" % (motor,))
        return math.radians((tick - intercept) / slope)

    if motor == 0:
        return math.radians((tick - 260) * 180 / (440 - 60))
    if motor == 1:
        return math.radians(-(400 - tick) * 180 / (400 - 100))
    if motor == 2:
        return math.radians(180 - (tick - 100) * 180 / (400 - 100))
    if motor == 3:
        return math.radians(90 - (tick - 470) * 180 / (500 - 100))
    raise ValueError("motor must be 0..3, got %r" % (motor,))


def calculate_alpha(theta_1, theta_2):
    """Legacy gripper-levelling rule. Identity: alpha = pi/2 + q2 + q3
    (independent of q4)."""
    return 3 * np.pi / 2 - (theta_1 + theta_2)


def wrist_pitch_tick(q4):
    """q4 (wrist pitch, rad) -> elbow_y tick, mode="servo"."""
    return WRIST_CENTRE_TICK - math.degrees(q4) * WRIST_TICKS_PER_DEG


def wrist_pitch_rad(tick):
    """Inverse of wrist_pitch_tick."""
    return math.radians((WRIST_CENTRE_TICK - tick) / WRIST_TICKS_PER_DEG)


def wrist_rot_tick(rad):
    """wrist_rot (gripper roll, rad) -> its PCA9685 tick.

    Single definition of this map: serial_arm_driver_node sends through it
    and grasp_orchestrator_node plans against wrist_rot_limits_rad(), so a
    correction here (in particular flipping WRIST_ROT_TICKS_PER_DEG's sign
    if the wrist rolls the wrong way) reaches both at once.
    """
    return WRIST_ROT_NEUTRAL_TICK + math.degrees(rad) * WRIST_ROT_TICKS_PER_DEG


def wrist_rot_rad(tick):
    """Inverse of wrist_rot_tick."""
    return math.radians((tick - WRIST_ROT_NEUTRAL_TICK) / WRIST_ROT_TICKS_PER_DEG)


def wrist_rot_limits_rad():
    """(min, max) roll in radians reachable within TICK_RANGES["wrist_rot"].

    Asymmetric about neutral on this arm (roughly -58 to +67 degrees), and
    NOT the +/-90 a grasp planner would like: some potato orientations
    simply cannot be squared up, which is a fact about the servo travel and
    has to be handled rather than assumed away.
    """
    lo_tick, hi_tick = TICK_RANGES["wrist_rot"]
    a, b = wrist_rot_rad(lo_tick), wrist_rot_rad(hi_tick)
    return (min(a, b), max(a, b))


def joint_ticks(q, mode="servo"):
    """Joint angles -> the four positional ticks the firmware expects.

    q : sequence of 4 angles in radians, [base_z, base_x, shoulder_x, elbow_x]
        (i.e. ik_p.py's theta5[1:5], without the leading OriginLink zero).
    mode : "servo" (default) or "legacy".

    Returns a dict keyed by JOINT_NAMES. Values are floats, unclamped and
    unrounded: pass them through check_ticks() before sending.
    """
    q = list(q)
    if len(q) != 4:
        raise ValueError(
            "q must have 4 elements [base_z, base_x, shoulder_x, elbow_x], "
            "got %d" % len(q))

    ticks = {
        "base_z": rad_to_pwm(q[0], 0),
        "base_y": rad_to_pwm(q[1], 1),
        "shoulder_y": rad_to_pwm(q[2], 2),
    }

    if mode == "servo":
        ticks["elbow_y"] = wrist_pitch_tick(q[3])
    elif mode == "legacy":
        ticks["elbow_y"] = rad_to_pwm(calculate_alpha(abs(q[1]), np.pi - q[2]), 3)
    else:
        raise ValueError("mode must be 'servo' or 'legacy', got %r" % (mode,))

    return ticks


def ticks_to_q(ticks, mode="servo"):
    """Best-effort inverse of joint_ticks, for telemetry display.

    Only exact for mode="servo". Under "legacy" the elbow_y tick encodes the
    levelling angle alpha, not q4, so q4 is unrecoverable from the wire and
    comes back as None.
    """
    q = [
        pwm_to_rad(ticks["base_z"], 0),
        pwm_to_rad(ticks["base_y"], 1),
        pwm_to_rad(ticks["shoulder_y"], 2),
    ]
    q.append(wrist_pitch_rad(ticks["elbow_y"]) if mode == "servo" else None)
    return q


def check_ticks(ticks, tick_min=None, tick_max=None):
    """Range-check BEFORE sending, because the firmware clamps silently and
    still returns 200 OK.

    Looks up each joint's own range in TICK_RANGES by name. tick_min/
    tick_max are an override applied to EVERY joint if given (kept only for
    callers that truly want one blanket range); normal use passes neither
    and gets the real per-joint ranges.

    Returns (ok, offenders) where offenders is a list of
    (name, tick, "low"|"high"|"nan") for every joint outside the window.
    """
    offenders = []
    for name, value in ticks.items():
        lo, hi = TICK_RANGES.get(name, (TICK_MIN, TICK_MAX))
        if tick_min is not None:
            lo = tick_min
        if tick_max is not None:
            hi = tick_max
        if value is None or not math.isfinite(value):
            offenders.append((name, value, "nan"))
        elif value < lo:
            offenders.append((name, value, "low"))
        elif value > hi:
            offenders.append((name, value, "high"))
    return (not offenders), offenders


def describe_offenders(offenders):
    """One-line human summary of check_ticks() offenders."""
    return ", ".join(
        "%s=%s (%s)" % (name, value if value is None else round(float(value), 1), why)
        for name, value, why in offenders
    )
