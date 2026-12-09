"""Bend-and-pull detachment geometry (readiness T3.5, report H4).

THE MOTION. After the fingers close: retreat along the approach axis
(bend_pull_retreat_m, 65 mm), then turn the held fruit SIDEWAYS about the
estimated abscission zone (AZ) until it has turned by the bend that alone
reaches the knuckle's bending limit, M_lim / k_knuckle (31.8 deg, the report's
"32 deg"), and hold there for at least three monitor ticks.

WHY SIDEWAYS (user decision 2026-10-29, from Report_results/T3/
bend_reach_scan.txt). The fruit-side pedicel is welded to the fruit, so the
knuckle bends only when the FRUIT'S ORIENTATION turns: the gripper must turn
rigidly about the AZ. In the arm's vertical plane that rotation is exact, but
toward the robot the wrist pitch hits +90 deg after 2-16 deg, and toward the
plant it swings the fruit back into the canopy. About the TOOL AXIS through
the AZ (a sideways bend, using the free wrist roll) the full 31.8 deg is
reachable from every tested grasp pose.

THE RESIDUAL TWIST, AND WHY IT IS ACCEPTED (user decision 2026-10-30). That
rotation moves the jaw out of the arm's vertical plane, which only the base
yaw can follow, and the base yaw also turns the fruit about the near-vertical
pedicel. Five joints cannot remove it: each waypoint puts the jaw exactly on
the rotated point with the tool pitch unchanged, and picks the wrist roll
that best matches the rotated orientation (swing-twist about the tool axis);
what is left (MEASURED 3.9-4.9 deg at 31.8 deg, Report_results/T3/
bend_side_scan.txt) is a twist about the pedicel. pedicel_twist:=true gives the
simulated pedicel the twist spring that absorbs it.

THE AZ IS ESTIMATED, NOT MEASURED: the jaw centre at close (the fingers close
on the fruit centre) plus the cultivar's knuckle-to-centre lever straight up
(visual_servo_core.cultivar.pedicel_lever_m). The knuckle bend the plant
actually reaches is measured only in simulation (the abscission monitor logs
it at detachment); the sequencer knows only its own rotation.
"""
import math

import numpy as np

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import vs_common as V

UP = np.array([0.0, 0.0, 1.0])
#: a joint change per arc step above this is a discontinuity (see plan_side_arc)
JUMP_RAD = math.pi / 4


def pitch(q):
    """Tool pitch Sigma = q2 + q3 + q4 (arm_kin.ik's convention)."""
    return float(q[1] + q[2] + q[3])


def az_estimate(jaw_at_close, lever_m):
    """The abscission zone: lever_m straight above the fruit centre."""
    return np.asarray(jaw_at_close, float) + lever_m * UP


def rot(axis, a):
    """Rotation matrix by angle a about the unit vector axis (Rodrigues)."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s, C = math.cos(a), math.sin(a), 1.0 - math.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def tool_R(q, roll):
    """Gripper orientation: the wrist frame of q[:4], rolled about tool z."""
    return K.fkine(np.asarray(q, float)[:4])[:3, :3] @ rot([0, 0, 1], roll)


def angle_of(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def best_roll(q4, R_desired):
    """(roll, residual_rad): the roll whose orientation is nearest R_desired --
    the twist of the residual rotation about tool z (swing-twist)."""
    Rr = tool_R(q4, 0.0).T @ R_desired
    qw = 0.5 * math.sqrt(max(0.0, 1.0 + np.trace(Rr)))
    qz = (Rr[1, 0] - Rr[0, 1]) / (4.0 * qw) if qw > 1e-9 else 0.0
    roll = 2.0 * math.atan2(qz, qw)
    return roll, angle_of(tool_R(q4, roll).T @ R_desired)


def plan_side_arc(q_start, az, total_rad, step_rad, side=1, gripper_len=K.GRIPPER_LEN_DEFAULT):
    """(waypoints [5 joints], rotations, residuals, why) for the sideways bend.

    q_start: the 5 joints at the end of the retreat (roll included). Each step
    rotates the jaw by side*rot about the tool axis through az; q[:4] from the
    exact IK at the unchanged pitch, q[4] the best roll, unwrapped next to the
    previous one. Stops at the first unreachable step (IK reason), a joint
    outside the planner bounds (vs_common.LIMITS), or a discontinuity: ik() is
    always elbow-up, so the only jumps it makes are q4's 2*pi wrap or q1's pi
    flip by the base axis; JUMP_RAD sits far below both and far above a
    smooth step (MEASURED: 0.088 rad per 1 deg of arc).
    """
    q_start = np.asarray(q_start, float)
    t = K.tool_axis(q_start[:4])
    jaw0 = K.jaw_position(q_start[:4], gripper_len)
    sig0 = pitch(q_start)
    R0 = tool_R(q_start, q_start[4])
    q_prev = q_start.copy()
    qs, rots, res = [], [], []
    n = max(1, int(math.ceil(abs(total_rad) / step_rad - 1e-9)))
    for k in range(1, n + 1):
        r = min(k * step_rad, abs(total_rad))
        Rt = rot(t, side * r)
        jaw = np.asarray(az, float) + Rt @ (jaw0 - np.asarray(az, float))
        q4, info = K.ik(jaw, sig0, gripper_len)
        if q4 is None:
            return qs, rots, res, "stopped at %.1f deg: %s" % (math.degrees(r), info["reason"])
        roll, residual = best_roll(q4, Rt @ R0)
        roll = q_prev[4] + math.remainder(roll - q_prev[4], 2.0 * math.pi)
        q = np.append(q4, roll)
        out = [V.JOINT_ORDER[i] for i in range(5)
               if not V.LIMITS[i, 0] - 1e-9 <= q[i] <= V.LIMITS[i, 1] + 1e-9]
        if out:
            return qs, rots, res, ("stopped at %.1f deg: %s outside the planner bounds"
                                   % (math.degrees(r), ", ".join(out)))
        jump = float(np.max(np.abs(q - q_prev)))
        if jump > JUMP_RAD:
            return qs, rots, res, ("stopped at %.1f deg: joint jump %.3f rad > %.3f "
                                   "(discontinuity)" % (math.degrees(r), jump, JUMP_RAD))
        qs.append(q)
        rots.append(r)
        res.append(residual)
        q_prev = q
    return qs, rots, res, "ok"
