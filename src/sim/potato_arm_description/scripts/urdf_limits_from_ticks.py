#!/usr/bin/env python3
"""Print the URDF <limit> values implied by the firmware's servo tick ranges.

The URDF's joint limits must describe the arm's PHYSICAL travel, and that
travel is defined by two things: robot_arm_controller.ino's SERVO_LIMITS (the
ticks the firmware will actually write) and arm_ticks' tick->angle map. Change
either -- in particular, run calibrate_joint_node.py and get a measured map --
and these limits must be regenerated, or the model will once again disagree
with the real arm.

    python3 src/sim/potato_arm_description/scripts/urdf_limits_from_ticks.py

Copy the printed lower/upper into potato_arm.urdf.xacro. It deliberately does
NOT rewrite the xacro for you: the file carries hand-written provenance
comments next to each limit that a generator would trample.
"""
import math
import sys

from potato_arm_kinematics import arm_kin, arm_ticks

# robot_arm_controller.ino SERVO_LIMITS, channels 0..5.
SERVO_LIMITS = {
    "base_z": (-10, 500),
    "base_y": (100, 400),
    "shoulder_y": (120, 400),
    "elbow_y": (120, 540),
    "wrist_rot": (120, 400),
    "gripper": (200, 310),
}
MOTOR = {"base_z": 0, "base_y": 1, "shoulder_y": 2}


def main():
    arm_ticks.load_calibration()
    calibrated = sorted(arm_ticks.CALIBRATION) or "none (using the hand-fit map)"
    print("calibration in use: %s\n" % (calibrated,))

    rows = []
    for name in ("base_z", "base_y", "shoulder_y"):
        lo_t, hi_t = SERVO_LIMITS[name]
        a = arm_ticks.pwm_to_rad(lo_t, MOTOR[name])
        b = arm_ticks.pwm_to_rad(hi_t, MOTOR[name])
        rows.append((name, (lo_t, hi_t), min(a, b), max(a, b)))

    lo_t, hi_t = SERVO_LIMITS["elbow_y"]
    a = arm_ticks.wrist_pitch_rad(lo_t)
    b = arm_ticks.wrist_pitch_rad(hi_t)
    rows.append(("elbow_y", (lo_t, hi_t), min(a, b), max(a, b)))

    lo_t, hi_t = SERVO_LIMITS["wrist_rot"]
    a = math.radians((lo_t - arm_ticks.WRIST_ROT_NEUTRAL_TICK) / arm_ticks.WRIST_ROT_TICKS_PER_DEG)
    b = math.radians((hi_t - arm_ticks.WRIST_ROT_NEUTRAL_TICK) / arm_ticks.WRIST_ROT_TICKS_PER_DEG)
    rows.append(("wrist_rot", (lo_t, hi_t), min(a, b), max(a, b)))

    print("%-12s %-14s %-24s %s" % ("joint", "ticks", "URDF <limit>", "degrees"))
    print("-" * 78)
    for name, (lo_t, hi_t), lo, hi in rows:
        print('%-12s %-14s lower="%.4f" upper="%.4f"   %7.1f .. %7.1f' % (
            name, "%d..%d" % (lo_t, hi_t), lo, hi, math.degrees(lo), math.degrees(hi)))

    print("\nplanner envelope for comparison (arm_kin.JOINT_BOUNDS):")
    for i, n in enumerate(arm_kin.JOINT_NAMES):
        b = arm_kin.JOINT_BOUNDS[i]
        print("  %-12s %7.1f .. %7.1f deg" % (n, math.degrees(b[0]), math.degrees(b[1])))

    print("\nSanity check -- robot_arm_controller.ino's own poses through this map:")
    for label, ticks in (("Home", [260, 100, 120, 480]), ("Camera", [260, 240, 360, 390])):
        q = [arm_ticks.pwm_to_rad(ticks[0], 0), arm_ticks.pwm_to_rad(ticks[1], 1),
             arm_ticks.pwm_to_rad(ticks[2], 2), arm_ticks.wrist_pitch_rad(ticks[3])]
        jaw = arm_kin.jaw_position(q, 0.050)
        flag = ""
        if jaw[0] < 0:
            flag = "   <-- jaw is BEHIND the base; suspect map"
        print("  %-7s q = %-32s jaw = [%6.3f %6.3f %6.3f]%s" % (
            label, [round(math.degrees(v), 1) for v in q], jaw[0], jaw[1], jaw[2], flag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
