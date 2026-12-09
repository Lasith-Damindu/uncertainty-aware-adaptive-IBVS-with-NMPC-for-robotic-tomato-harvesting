"""Kinematics + trajectory generation for the real 4-DOF arm chain.

ROS port of Implementation Video/src-python codes/src/arm_kin.py. The
STRUCTURE of the math is that module's (closed-form planar 2-link IK under
a yaw), but the GEOMETRY is no longer identical to it: as of 2026-08-02
the link constants are measured from the manufacturer's CAD
(src/YFRobot_6DOF_Model/model.dae) and two offsets the original chain
ignored are modeled -- R0 (shoulder pivot in front of the yaw axis) and
GRIPPER_CX (roll axis offset from the wrist pivot). The original values
survive only in git history; the old ik_p.py cross-check numbers
(7e-17 m / 1.3e-16 m round trips) applied to the old constants.

    fkine(q)                 forward kinematics (wrist pose)
    jaw_position(q, gl)      where the gripper jaw centre actually is
    ik(jaw, pitch, gl)       CLOSED-FORM inverse kinematics
    ik_best_pitch(jaw, gl)   IK with the achievable tool pitch nearest vertical
    plan(waypoints, ...)     time-optimal, velocity-limited joint trajectory
    validate(traj)           joint limits + servo ticks, BEFORE anything moves

===========================================================================
WHY THE IK IS CLOSED FORM AND NOT ikpy / KDL
===========================================================================
An iterative optimiser always returns *something*, including for targets
that are unreachable, and can silently return its closest attempt with
joints outside their bounds. For a service about to move real servos that
is the wrong tool: ik() returns None when a target is genuinely unreachable
instead of guessing, and reports which joint limit blocked it. This is why
potato_arm_kinematics ships its own ComputeIK/PlanTrajectory services
instead of relying on MoveIt's default KDL plugin for motion.

===========================================================================
THE ONE THING THAT SURPRISES EVERYONE
===========================================================================
Tool pitch is exactly Sigma = q2 + q3 + q4, so q4 = wrap(Sigma - q2 - q3):
the wrist absorbs the whole accumulated arm pitch, and q2+q3 is fixed by
where the jaw has to be. With elbow_x limited to +/-90 deg the achievable
pitch at any point is only Sigma in [q2+q3-90, q2+q3+90].

Consequence: a straight-down grasp needs |q4| of 97-178 deg depending on
height and radius, so it is impossible almost everywhere. Use
ik_best_pitch() and accept an oblique approach, or measure the real wrist
travel and widen the bound in JOINT_BOUNDS. See
REAL_GRASP_RUNBOOK.md ("The grasp is oblique, not top-down") and
WORKSPACE_ANALYSIS.md under "MATLAB Scripts.../Hybrid control all
programmes/" for the full derivation.

Note on names: this module's JOINT_NAMES follow ik_p.py's kinematic
convention (base_z, base_x, shoulder_x, elbow_x). potato_arm_kinematics.
arm_ticks and the URDF/firmware wire protocol instead use
(base_z, base_y, shoulder_y, elbow_y) for the SAME four joints -- q[1] is
"base_x" here and "base_y" on the wire, etc. This mismatch is inherited
from the original codebase; joint_ticks() is the translation point between
the two.
"""
import math

import numpy as np

from potato_arm_kinematics.arm_ticks import joint_ticks, check_ticks

# --- chain, MEASURED from the manufacturer's CAD ---------------------------
# Values below were re-measured on 2026-08-02 from the assembled arm in
# src/YFRobot_6DOF_Model/model.dae (SketchUp export of the real YFRobot
# 6-DOF kit), by locating the six servo output-shaft axes. They replace the
# inherited ik_p.py '3dof_arm' constants (L1=0.105, L2=0.130, PIVOT_Z=0.122),
# which were never measured against this hardware. Keep these in sync with
# potato_arm_description/urdf/potato_arm.urdf.xacro.
L1 = 0.1005         # base_x  -> shoulder_x
L2 = 0.1262         # shoulder_x -> elbow_x (the wrist)
PIVOT_Z = 0.0909    # height of the base_x/shoulder pivot above the base plate
R0 = 0.0098         # the base_x pivot sits this far IN FRONT of the yaw
                    # axis (CAD; the old model wrongly made them coaxial)
REACH = L1 + L2

# The wrist_rot (roll) axis -- and with it the jaw centre -- is offset
# GRIPPER_CX along the tool-frame x from the wrist pivot (CAD: -0.0129 m).
# jaw = wrist + gl * tool_z + GRIPPER_CX * tool_x; ik() inverts exactly
# that, so the closed form is unchanged in character.
GRIPPER_CX = -0.0129
# Default wrist-pivot -> jaw-centre distance along the tool axis.
#
# 0.1654, NOT 0.165, AND THE DIFFERENCE WAS MEASURED BEFORE IT WAS CHANGED.
# The old value was a rounded CAD figure (claw pivot 0.133 m, fingertips
# 0.207 m, pad midpoint ~0.165 m). The URDF the simulator actually spawns
# composes this length from two declared numbers instead:
#
#     ROLL_OFF_Z 0.0154 + JAW_CENTER_Z 0.150 = 0.1654
#
# MEASURED 2026-08-24 (D-16, Option B, phase 3) by running 2000 random
# feasible postures through BOTH models -- this closed form, and a
# ua_ibvs_control.SerialChain built from the spawned robot_description:
#
#     gripper_len 0.165   -> max disagreement 4.000e-04 m  (constant:
#                            max = mean = p99, i.e. a fixed length, not a
#                            posture-dependent error)
#     gripper_len 0.1654  -> max disagreement 1.119e-16 m  (machine precision)
#
# So the two are not approximations of each other; they are the SAME model
# with one constant rounded, and 0.4 mm of systematic bias sat in every
# commanded jaw position because of it. This is exactly the drift
# ua_ibvs_control/kinematics.py's header warns about: "A second copy of a link
# length in a controller is how the model and the robot drift apart without
# anything raising -- the arm merely misses."
#
# ADOPTED 0.1654 because that is what the simulator spawns, and every result
# in this workspace is produced in simulation. TODO(unverified): if the REAL
# arm is ever driven from this module, re-measure the pad midpoint on the
# hardware -- the CAD figure and the URDF may genuinely differ by 0.4 mm on
# the physical claw, and this constant would then need to be per-target.
GRIPPER_LEN_DEFAULT = 0.1654

JOINT_BOUNDS = np.array([[-np.pi/2,   np.pi/2],     # base_z      yaw
                         [-3*np.pi/4, 0.0],         # base_x      pitch
                         [0.0,        np.pi],       # shoulder_x  pitch
                         [-np.pi/2,   np.pi/2]])    # elbow_x     WRIST pitch
JOINT_NAMES = ["base_z", "base_x", "shoulder_x", "elbow_x"]

TRANS = np.array([[0, 0, PIVOT_Z], [R0, 0, 0], [L1, 0, 0], [L2, 0, 0]])
AXES = np.array([[0, 0, 1.], [0, 1., 0], [0, 1., 0], [0, 1., 0]])


def _rot(axis, t):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t)*K + (1-math.cos(t))*(K @ K)


def fkine_upto(q, n):
    """4x4 pose of the link frame reached after applying the first n joints.

    n = 4 is fkine (the wrist). n = 3 is shoulder_y_link, which is where the
    camera is mounted -- see vs_common.camera_pose. Each step translates by
    TRANS[i] and THEN rotates about AXES[i], so the frame returned for n
    already carries joint n-1's rotation.

    Note the consequence for n = 3 vs 4: TRANS[3] = [L2, 0, 0] is applied
    before elbow_y's rotation, so the wrist ORIGIN is
    p_shoulder + R_shoulder @ [L2, 0, 0] and does not depend on elbow_y at
    all. elbow_y only reorients. That is why a camera on shoulder_y_link is
    moved by exactly three joints while the jaw is still moved by four.
    """
    if not 0 <= n <= 4:
        raise ValueError("n must be in 0..4, got %r" % (n,))
    T = np.eye(4)
    for i in range(n):
        Tt = np.eye(4); Tt[:3, 3] = TRANS[i]
        Tr = np.eye(4); Tr[:3, :3] = _rot(AXES[i], q[i])
        T = T @ Tt @ Tr
    return T


def fkine(q):
    """4x4 pose of the wrist (the kinematic end effector)."""
    return fkine_upto(q, 4)


def tool_axis(q):
    """Unit approach vector of the gripper, in the base frame."""
    return fkine(q)[:3, :3] @ np.array([0, 0, 1.])


def jaw_position(q, gripper_len=GRIPPER_LEN_DEFAULT):
    """Where the jaw centre is. This, not the wrist, is what must land on
    the potato -- the difference is the whole gripper length, plus the
    fixed GRIPPER_CX offset of the roll axis from the wrist pivot (CAD)."""
    T = fkine(q)
    return (T[:3, 3]
            + gripper_len * (T[:3, :3] @ np.array([0, 0, 1.]))
            + GRIPPER_CX * (T[:3, :3] @ np.array([1., 0, 0])))


def in_bounds(q, margin=0.0):
    return bool(np.all(q >= JOINT_BOUNDS[:, 0] - 1e-9 + margin) and
                np.all(q <= JOINT_BOUNDS[:, 1] + 1e-9 - margin))


def _wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def ik(jaw_xyz, tool_pitch, gripper_len=GRIPPER_LEN_DEFAULT):
    """Exact IK. Returns (q, info). q is None if it cannot be solved.

    tool_pitch: Sigma in radians. +/-pi = straight down, pi/2 = horizontal.

    The closed form is unchanged in character: the jaw offset (gripper_len
    along tool z plus GRIPPER_CX along tool x) and the R0 shoulder offset
    are subtracted from the target first, then the 2-link triangle is
    solved between the shoulder pivot and the wrist exactly as before.
    """
    x, y, z = map(float, jaw_xyz)
    q1 = math.atan2(y, x)

    sp, cp = math.sin(tool_pitch), math.cos(tool_pitch)
    r = math.hypot(x, y) - gripper_len * sp - GRIPPER_CX * cp - R0
    ze = z - gripper_len * cp + GRIPPER_CX * sp
    dz = ze - PIVOT_Z
    D = math.hypot(r, dz)

    c3 = (D*D - L1*L1 - L2*L2) / (2*L1*L2)
    if abs(c3) > 1:
        return None, {"reason": "unreachable: wrist would be %.4f m from "
                                 "the pivot, max %.4f m" % (D, REACH)}
    q3 = math.acos(max(-1.0, min(1.0, c3)))          # elbow-up: shoulder_x >= 0
    q2 = math.atan2(-dz, r) - math.atan2(L2*math.sin(q3), L1 + L2*math.cos(q3))
    q4 = _wrap(tool_pitch - q2 - q3)

    q = np.array([q1, q2, q3, q4])
    bad = [i for i in range(4)
           if q[i] < JOINT_BOUNDS[i, 0] - 1e-9 or q[i] > JOINT_BOUNDS[i, 1] + 1e-9]
    if bad:
        why = "; ".join(
            "%s = %.1f deg outside [%.0f, %.0f]" % (
                JOINT_NAMES[i], math.degrees(q[i]),
                math.degrees(JOINT_BOUNDS[i, 0]), math.degrees(JOINT_BOUNDS[i, 1]))
            for i in bad)
        return None, {"reason": why, "q_raw": q,
                       "q2_plus_q3_deg": math.degrees(q2 + q3),
                       "achievable_pitch_deg": (math.degrees(q2+q3) - 90,
                                                 math.degrees(q2+q3) + 90)}
    return q, {"reason": "ok", "pitch_deg": math.degrees(tool_pitch),
               "off_vertical_deg": min(abs(math.degrees(tool_pitch) - 180),
                                       abs(math.degrees(tool_pitch) + 180))}


def ik_best_pitch(jaw_xyz, gripper_len=GRIPPER_LEN_DEFAULT, step_deg=2,
                  require_ticks=True):
    """IK using the achievable tool pitch closest to straight down.

    require_ticks also demands that every servo tick land inside the
    firmware's clamp window, so a pose that would be silently clamped is
    never selected.
    """
    best = None
    for sd in range(-180, 181, step_deg):
        q, info = ik(jaw_xyz, math.radians(sd), gripper_len)
        if q is None:
            continue
        if require_ticks and not check_ticks(joint_ticks(q))[0]:
            continue
        off = min(abs(sd - 180), abs(sd + 180))
        if best is None or off < best[2]:
            best = (q, sd, off)
    if best is None:
        return None, {"reason": "no achievable tool pitch at this point "
                                 "(joint limits or servo tick range)"}
    q, sd, off = best
    return q, {"reason": "ok", "pitch_deg": sd, "off_vertical_deg": off}


# ===========================================================================
# Jacobians
# ===========================================================================
def jacob_wrist(q):
    """6x4 base-frame geometric Jacobian [v; w] of the WRIST frame.

    Column 4 has a zero linear part: q4 rotates the wrist without
    translating it, because the 0.130 m link translation happens before
    that rotation. That is correct and the controller relies on it.
    """
    T = np.eye(4)
    origins, dirs = [], []
    for i in range(4):
        Tt = np.eye(4); Tt[:3, 3] = TRANS[i]
        T = T @ Tt
        origins.append(T[:3, 3].copy())
        dirs.append(T[:3, :3] @ AXES[i])
        Tr = np.eye(4); Tr[:3, :3] = _rot(AXES[i], q[i])
        T = T @ Tr
    p = T[:3, 3]
    J = np.zeros((6, 4))
    for i in range(4):
        J[:3, i] = np.cross(dirs[i], p - origins[i])
        J[3:, i] = dirs[i]
    return J


def jacob_jaw(q, gripper_len, h=1e-7):
    """3x4 Jacobian of the JAW CENTRE position.

    Not the same as jacob_wrist[:3]: q4 does not move the wrist but it DOES
    swing the jaw through an arc of radius gripper_len.
    """
    q = np.asarray(q, float)
    p0 = jaw_position(q, gripper_len)
    J = np.zeros((3, 4))
    for i in range(4):
        dq = q.copy(); dq[i] += h
        J[:, i] = (jaw_position(dq, gripper_len) - p0) / h
    return J


# ===========================================================================
# Trajectory generation
# ===========================================================================
def _quintic(u):
    """Smooth 0->1 with zero velocity and acceleration at both ends. Keeps
    the servos from being asked to step discontinuously, which on cheap
    hobby servos shows up as overshoot and a twitch at every waypoint."""
    return 10*u**3 - 15*u**4 + 6*u**5


def segment(q_from, q_to, vmax, rate_hz):
    """Time-optimal single move: the slowest joint sets the duration, all
    joints are then scaled onto that duration so they arrive together
    (synchronised, so the tool path stays predictable) and smoothed."""
    q_from = np.asarray(q_from, float)
    q_to = np.asarray(q_to, float)
    d = q_to - q_from
    # a quintic's peak velocity is 1.875x the average, so allow for it
    T = float(np.max(np.abs(d)) / vmax * 1.875) if np.any(d) else 0.0
    n = max(int(math.ceil(T * rate_hz)), 1)
    return np.array([q_from + d * _quintic(k / n) for k in range(1, n + 1)]), T


def plan(waypoints, vmax=0.6, rate_hz=10.0, dwell=None):
    """Chain segments into one trajectory.

    waypoints : list of 4-vectors, starting at the CURRENT pose
    vmax      : rad/s per joint
    rate_hz   : command rate to the ESP32
    dwell     : optional list, seconds to hold after each waypoint

    Returns (traj Nx4, total_seconds, per-segment durations).
    """
    traj = [np.asarray(waypoints[0], float)]
    durations = []
    for i in range(1, len(waypoints)):
        seg, T = segment(traj[-1], waypoints[i], vmax, rate_hz)
        traj.extend(seg)
        durations.append(T)
        if dwell and i - 1 < len(dwell) and dwell[i-1] > 0:
            hold = int(round(dwell[i-1] * rate_hz))
            traj.extend([traj[-1]] * hold)
    traj = np.array(traj)
    return traj, len(traj) / rate_hz, durations


def validate(traj, gripper_len=GRIPPER_LEN_DEFAULT):
    """Check a whole trajectory BEFORE any of it is sent. Returns a report.

    This is the guard that matters. The firmware clamps out-of-range ticks
    and still answers HTTP 200, so a bad trajectory does not fail loudly --
    it just quietly stops tracking. Catch it here.
    """
    traj = np.atleast_2d(traj)
    rep = {"n": len(traj), "ok": True, "limit_violations": [],
           "tick_violations": [], "tick_range": {}, "jaw_path": []}

    for k, q in enumerate(traj):
        for i in range(4):
            if q[i] < JOINT_BOUNDS[i, 0] - 1e-9 or q[i] > JOINT_BOUNDS[i, 1] + 1e-9:
                rep["ok"] = False
                rep["limit_violations"].append(
                    (k, JOINT_NAMES[i], math.degrees(q[i])))
        ok, bad = check_ticks(joint_ticks(q))
        if not ok:
            rep["ok"] = False
            rep["tick_violations"].append((k, bad))
        rep["jaw_path"].append(jaw_position(q, gripper_len))

    for name in ("base_z", "base_y", "shoulder_y", "elbow_y"):
        vals = [joint_ticks(q)[name] for q in traj]
        rep["tick_range"][name] = (min(vals), max(vals))

    rep["jaw_path"] = np.array(rep["jaw_path"])
    return rep
