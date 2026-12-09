"""Test T2 — MATH_SPEC Part 9.

    W(q) from Eq. (11)/(13) vs. finite difference of forward kinematics +
    projection.  Pass criterion: relative error < 1e-5.  THIS IS THE SIGN
    CHECK.

MATH_SPEC 2.2: "Sign and frame conventions here are the single most common
source of a servo that diverges 'for no reason.' ... Do not reason your way to
the sign — measure it."

Nothing here re-derives Eq. (11) or Eq. (13). The reference is built entirely
from forward kinematics and the pinhole projection: put a static point in the
world, move the joints, see where its image goes. If the analytic chain
disagrees, the analytic chain is wrong.

WHAT A FAILURE HERE LOOKS LIKE IN THE FIELD, and why the test earns its keep:
this workspace has already shipped two bugs of exactly this class. R_CAM_OPT
was once the transpose of the correct matrix — still orthonormal, camera
POSITION still matched tf to 0.1 mm, nothing raised, and only IBVS broke. The
sphere-radius row of L was once fully negated. Both were found by central-
differencing against Gazebo, not by reading the algebra.

DOF-AGNOSTIC. The random chains run at n = 4, 5 and 6, and the real-URDF cases
cover the 6-DOF generic6r stand-in and the 5-DOF potato_arm. MATH_SPEC assumes
6; nothing in the implementation may (DESIGN_DECISIONS D-16).
"""

import os
import subprocess

import numpy as np
import yaml
import pytest

from ua_ibvs_control.geometry import (
    interaction_matrix_point_pixel,
    stack_interaction_matrix,
    project_pixels,
    twist_transform,
    feature_jacobian_eye_in_hand,
    feature_jacobian_eye_to_hand,
)
from ua_ibvs_control.kinematics import (
    Joint, SerialChain, rpy_to_matrix, transform,
)

REL_TOL = 1e-5
SEED = 20260817

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# The benchmark camera's own geometry: the simulated Gemini 305's render size
# and colour HFOV from potato_arm_description/config/gemini305.yaml (D-55),
# through the pinhole relation the renderer applies. Derived, so the algebra is
# exercised at the intrinsics the rig actually runs.
with open(os.path.join(WS, "sim", "potato_arm_description", "config",
                       "gemini305.yaml")) as _fh:
    _CAM = yaml.safe_load(_fh)["gemini305"]
_W, _H = float(_CAM["sim"]["width"]), float(_CAM["sim"]["height"])
FX = (_W / 2.0) / np.tan(np.radians(float(_CAM["color"]["hfov_deg"])) / 2.0)
K = np.array([[FX, 0.0, _W / 2.0],
              [0.0, FX, _H / 2.0],
              [0.0, 0.0, 1.0]])


# --------------------------------------------------------------- utilities

def inv(T):
    """Inverse of a homogeneous transform, by structure rather than by solve."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def to_camera(T_bc, P_world):
    """A base-frame point expressed in the camera OPTICAL frame."""
    P = np.append(np.asarray(P_world, dtype=float), 1.0)
    return (inv(T_bc) @ P)[:3]


def cV_from_eTc(T_ec):
    """cV_e of Eq. (10), built from the eye-in-hand transform eT_c.

    cR_e and ct_e are the rotation and translation from F_e to F_c, i.e. the
    INVERSE of eT_c. Feeding eT_c straight in is a plausible, orthonormal,
    entirely wrong answer — it is the same class of error as R_CAM_OPT's
    transpose, and it is what this test exists to reject.
    """
    T_ce = inv(T_ec)
    return twist_transform(T_ce[:3, :3], T_ce[:3, 3])


def numeric_ds_dq(s_of_q, q, h=1e-7):
    """Central-difference Jacobian of the feature vector w.r.t. q."""
    q = np.asarray(q, dtype=float)
    cols = []
    for i in range(q.size):
        dq = np.zeros_like(q)
        dq[i] = h
        cols.append((np.asarray(s_of_q(q + dq)).ravel()
                     - np.asarray(s_of_q(q - dq)).ravel()) / (2.0 * h))
    return np.column_stack(cols)


def rel_error(num, ana):
    """||num - ana||_inf / max(||num||_inf, 1) — scale-free but not blind.

    The max(.., 1) floor keeps a near-zero column (a joint that barely moves
    the image at this pose) from turning a tiny absolute residual into a huge
    relative one, which would make the test fail on arithmetic rather than on
    modelling.
    """
    num, ana = np.asarray(num), np.asarray(ana)
    return float(np.max(np.abs(num - ana)) / max(float(np.max(np.abs(num))), 1.0))


def random_chain(rng, n):
    """A random n-joint revolute chain with plausible link scales.

    Random rather than a textbook manipulator: a chain with axes aligned to the
    base frame lets a swapped [v; omega] twist ordering agree by accident on
    several columns. Generic geometry does not.
    """
    joints = []
    for i in range(n):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        joints.append(Joint("j%d" % (i + 1),
                            xyz=rng.uniform(-0.15, 0.15, 3),
                            rpy=rng.uniform(-np.pi, np.pi, 3),
                            axis=axis, movable=True))
    joints.append(Joint("flange", xyz=[0.0, 0.0, 0.05], rpy=[0, 0, 0],
                        movable=False))
    return SerialChain(joints)


def random_hand_eye(rng):
    """A constant eT_c with a real rotation, not a near-identity one."""
    return transform(rpy_to_matrix(rng.uniform(-np.pi, np.pi, 3)),
                     rng.uniform(-0.10, 0.10, 3))


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Camera pose bT_c whose OPTICAL frame points from `eye` at `target`.

    REP-103 optical axes: +Z forward, +X right, +Y down. Building this by hand
    rather than picking a pose and hoping is the difference between a test that
    exercises the equation and one that spends its draws on points behind the
    camera.
    """
    eye = np.asarray(eye, dtype=float)
    z = np.asarray(target, dtype=float) - eye
    z /= np.linalg.norm(z)
    up = np.asarray(up, dtype=float)
    if abs(float(z @ up)) > 0.99:              # degenerate: looking along up
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)                        # +X right
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                         # +Y down
    return transform(np.column_stack([x, y, z]), eye)


def visible_world_points(rng, T_bc, n, z_lo=0.25, z_hi=1.5):
    """Points that project inside the image and sit at a workable depth.

    Generated in the CAMERA frame and pushed out to the base frame, because
    sampling in the base frame and hoping they land in view wastes most draws
    and biases the ones that survive toward the image centre.
    """
    Z = rng.uniform(z_lo, z_hi, n)
    u = rng.uniform(80, 560, n)
    v = rng.uniform(60, 300, n)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    P_c = np.column_stack([x * Z, y * Z, Z])
    return np.array([(T_bc @ np.append(p, 1.0))[:3] for p in P_c])


# --------------------------------------------------- T2, eye-in-hand, random

@pytest.mark.parametrize("n_joints", [4, 5, 6])
def test_t2_eye_in_hand_random_chains(n_joints):
    """Eq. (11): ds/dq == L_s @ cV_e @ eJ_e(q), measured against FK.

    Run at n = 4, 5 and 6 so that neither the 6 of MATH_SPEC nor the 5 of the
    real arm is baked in anywhere.
    """
    rng = np.random.default_rng(SEED + n_joints)
    worst = 0.0
    worst_at = None

    for trial in range(6):
        chain = random_chain(rng, n_joints)
        T_ec = random_hand_eye(rng)
        q = rng.uniform(-1.0, 1.0, n_joints)

        T_bc = chain.fk(q) @ T_ec
        P_world = visible_world_points(rng, T_bc, 4)

        def s_of_q(qq):
            T = chain.fk(qq) @ T_ec
            return np.array([project_pixels(to_camera(T, P), K)
                             for P in P_world]).ravel()

        num = numeric_ds_dq(s_of_q, q)

        P_cam = np.array([to_camera(T_bc, P) for P in P_world])
        uv = np.array([project_pixels(P, K) for P in P_cam])
        L_s = stack_interaction_matrix(uv, P_cam[:, 2], K)
        ana, W = feature_jacobian_eye_in_hand(L_s, cV_from_eTc(T_ec),
                                              chain.jacobian_ee(q))

        assert W.shape == (6, n_joints)
        assert ana.shape == (2 * len(P_world), n_joints)

        err = rel_error(num, ana)
        if err > worst:
            worst, worst_at = err, (n_joints, trial)

    assert worst < REL_TOL, (
        "T2 FAILED (eye-in-hand, n=%d): relative error %.3e > tol %.3e, worst "
        "at n=%d trial %d. This is a SIGN or FRAME error in Eq. (10)/(11)/(12) "
        "— check cR_e vs eR_c, the [v; omega] twist ordering, and whether "
        "jacobian_base_to_ee was handed eR_b or its transpose."
        % (n_joints, worst, REL_TOL, worst_at[0], worst_at[1]))


def test_t2_eye_to_hand_random_chain():
    """Eq. (13): ds/dq == -L_s @ cV_b @ bJ_e(q), measured against FK.

    The camera is FIXED and the target rides on the arm. The leading minus is
    the entire difference from Eq. (11); without it the controller drives the
    error up at exactly the rate it should drive it down, with no other
    symptom.

    bJ_e MUST BE REFERENCED AT THE BASE ORIGIN, not at the end effector.
    "bJ_e" reads as the conventional geometric Jacobian, whose linear rows give
    the velocity of the EE ORIGIN — and that does not satisfy Eq. (13).
    Measured on this configuration:

        reference = EE origin (conventional bJ_e)     rel err 5.144e-01
        reference = BASE origin (spatial twist)       rel err 1.232e-09
        reference = the tracked point                 rel err 5.002e-01

    The spec's own wording settles it: 2.2 says "with cV_b constant", and cV_b
    is only constant when it relocates from the base origin — relocating from
    the EE origin would make it a function of q. Recorded as D-17.
    """
    rng = np.random.default_rng(SEED + 99)
    n = 6
    chain = random_chain(rng, n)
    q = rng.uniform(-0.8, 0.8, n)

    # one marker rigidly attached to the end effector
    P_ee = np.array([0.01, -0.008, 0.02])

    def point_world(qq):
        return (chain.fk(qq) @ np.append(P_ee, 1.0))[:3]

    # Camera parked 0.6 m off to one side and AIMED at the marker. The random
    # chain lands the end effector anywhere, so a fixed camera pose spends most
    # of its draws with the target behind the image plane.
    target = point_world(q)
    offset = np.array([0.3, -0.9, 0.35])
    eye = target + 0.6 * offset / np.linalg.norm(offset)
    T_bc = look_at(eye, target)
    T_cb = inv(T_bc)
    V_cb = twist_transform(T_cb[:3, :3], T_cb[:3, 3])

    def s_of_q(qq):
        return np.asarray(project_pixels(to_camera(T_bc, point_world(qq)), K))

    num = numeric_ds_dq(s_of_q, q)

    P_cam = to_camera(T_bc, point_world(q))
    uv = project_pixels(P_cam, K)
    L_s = interaction_matrix_point_pixel(uv[0], uv[1], P_cam[2], K)
    J_be = chain.jacobian_base(q, point=np.zeros(3))       # spatial: see above
    ana, _ = feature_jacobian_eye_to_hand(L_s, V_cb, J_be)

    err = rel_error(num, ana)
    assert err < REL_TOL, (
        "T2 FAILED (eye-to-hand): relative error %.3e > tol %.3e. If the "
        "magnitudes match and the signs do not, Eq. (13)'s leading minus is "
        "missing." % (err, REL_TOL))

    # The reference point is not a free choice. Pin the measurement that
    # settled it, so a later "tidy-up" back to the conventional bJ_e fails
    # here instead of shipping.
    conventional = chain.jacobian_base(q)                  # EE-origin ref
    ana_conv, _ = feature_jacobian_eye_to_hand(L_s, V_cb, conventional)
    assert rel_error(num, ana_conv) > 1e-2, (
        "the conventional EE-origin bJ_e now also satisfies Eq. (13); this "
        "configuration no longer discriminates the reference point (D-17)")

    # And state the sign claim as its own assertion, so a future edit that
    # drops the minus fails with a message that names the cause.
    without_minus = rel_error(num, -ana)
    assert without_minus > 1e-3, (
        "the eye-to-hand sign is not being exercised: +W and -W fit the "
        "measurement equally well (%.3e vs %.3e), so this configuration "
        "cannot detect a dropped minus" % (err, without_minus))


def test_t2_transposed_hand_eye_is_rejected():
    """A transposed cR_e must NOT pass T2 — the test has to have teeth.

    An orthonormal-but-wrong rotation is the failure mode that shipped here
    before. If this assertion ever fires, T2 has stopped discriminating and
    every downstream result built on it is unsupported.
    """
    rng = np.random.default_rng(SEED + 7)
    chain = random_chain(rng, 6)
    T_ec = random_hand_eye(rng)
    q = rng.uniform(-1.0, 1.0, 6)

    T_bc = chain.fk(q) @ T_ec
    P_world = visible_world_points(rng, T_bc, 4)

    def s_of_q(qq):
        T = chain.fk(qq) @ T_ec
        return np.array([project_pixels(to_camera(T, P), K)
                         for P in P_world]).ravel()

    num = numeric_ds_dq(s_of_q, q)
    P_cam = np.array([to_camera(T_bc, P) for P in P_world])
    uv = np.array([project_pixels(P, K) for P in P_cam])
    L_s = stack_interaction_matrix(uv, P_cam[:, 2], K)

    good, _ = feature_jacobian_eye_in_hand(L_s, cV_from_eTc(T_ec),
                                           chain.jacobian_ee(q))
    assert rel_error(num, good) < REL_TOL

    # the bug: use eT_c where cT_e was required
    bad_V = twist_transform(T_ec[:3, :3], T_ec[:3, 3])
    bad, _ = feature_jacobian_eye_in_hand(L_s, bad_V, chain.jacobian_ee(q))
    assert rel_error(num, bad) > 1e-2, (
        "T2 did not reject a transposed hand-eye transform; the test has lost "
        "its discriminating power")


def test_t2_swapped_twist_order_is_rejected():
    """A [omega; v] twist ordering must not pass. Eq. (6)'s columns assume
    [v; omega] and KDL, among others, does not."""
    rng = np.random.default_rng(SEED + 11)
    chain = random_chain(rng, 6)
    T_ec = random_hand_eye(rng)
    q = rng.uniform(-1.0, 1.0, 6)

    T_bc = chain.fk(q) @ T_ec
    P_world = visible_world_points(rng, T_bc, 4)

    def s_of_q(qq):
        T = chain.fk(qq) @ T_ec
        return np.array([project_pixels(to_camera(T, P), K)
                         for P in P_world]).ravel()

    num = numeric_ds_dq(s_of_q, q)
    P_cam = np.array([to_camera(T_bc, P) for P in P_world])
    uv = np.array([project_pixels(P, K) for P in P_cam])
    L_s = stack_interaction_matrix(uv, P_cam[:, 2], K)

    W = cV_from_eTc(T_ec) @ chain.jacobian_ee(q)
    swapped = np.vstack([W[3:, :], W[:3, :]])
    assert rel_error(num, L_s @ swapped) > 1e-2, (
        "a swapped [omega; v] twist ordering passed T2; the test has lost its "
        "discriminating power")


# ------------------------------------------------------ T2 on the real rigs

_XACRO_WHY = {}


def _ros_dist_packages():
    """ROS's dist-packages, derived from ROS_ROOT rather than hardcoded.

    Needed because a caller who sets PYTHONPATH by hand to reach this package
    (`PYTHONPATH=src python3 -m pytest`) REPLACES the entry setup.bash added,
    and the xacro subprocess then cannot import its own module. That failure
    turns these tests into silent skips, which is worse than a failure: the
    real-rig half of T2 would quietly stop running.
    """
    root = os.environ.get("ROS_ROOT")          # /opt/ros/<distro>/share/ros
    if not root:
        return None
    prefix = os.path.dirname(os.path.dirname(root))
    cand = os.path.join(prefix, "lib", "python3", "dist-packages")
    return cand if os.path.isdir(cand) else None


def _xacro(args):
    """Expand a xacro to a URDF string, or None with the reason recorded."""
    env = dict(os.environ)
    env["ROS_PACKAGE_PATH"] = os.path.join(WS, "src") + ":" + \
        env.get("ROS_PACKAGE_PATH", "")
    dist = _ros_dist_packages()
    if dist:
        env["PYTHONPATH"] = dist + ":" + env.get("PYTHONPATH", "")
    try:
        out = subprocess.run(["xacro"] + args, capture_output=True, env=env,
                             timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        _XACRO_WHY[args[0]] = "could not run xacro: %s" % exc
        return None
    if out.returncode != 0:
        _XACRO_WHY[args[0]] = ("xacro exited %d: %s"
                               % (out.returncode,
                                  out.stderr.decode()[-400:].strip()))
        return None
    return out.stdout.decode()


def _skip_reason(args):
    return ("xacro expansion unavailable — %s"
            % _XACRO_WHY.get(args[0], "unknown"))


RIGS = [
    # (id, xacro args, base link, ee link, expected dof)
    ("generic6r",
     [os.path.join(WS, "src/ua_ibvs_sim/urdf/robovam_sim.urdf.xacro")],
     "world", "tool0", 6),
    ("potato_arm",
     [os.path.join(WS, "src/ua_ibvs_sim/urdf/robovam_sim.urdf.xacro"),
      "arm:=potato_arm", "use_mimic:=false", "use_table:=false"],
     "world", "tool0", 5),
]


@pytest.mark.parametrize("rig_id,args,base,ee,dof",
                         RIGS, ids=[r[0] for r in RIGS])
def test_t2_on_shipped_urdf(rig_id, args, base, ee, dof):
    """Eq. (11) against the URDFs the benchmark actually spawns.

    The random-chain cases prove the algebra. This one proves the algebra is
    wired to THIS robot: the right link names, the right hand-eye transform,
    the right DOF. It reads the camera transform out of the URDF rather than
    taking it from a config, so a URDF edit that moves the camera and forgets
    the config cannot pass.
    """
    urdf = _xacro(args)
    if urdf is None:
        pytest.skip(_skip_reason(args))

    chain_e = SerialChain.from_urdf(urdf, base, ee)
    chain_c = SerialChain.from_urdf(urdf, base,
                                    "gemini305_left_camera_optical_frame")

    assert chain_e.dof == dof, (
        "%s: expected %d movable joints to tool0, got %d %s"
        % (rig_id, dof, chain_e.dof, chain_e.joint_names))
    assert chain_e.joint_names == chain_c.joint_names, (
        "%s: the camera and the end effector are not driven by the same "
        "joints in the same order — ee %s vs camera %s. Eq. (11) assumes an "
        "EYE-IN-HAND camera rigidly attached to F_e; if these differ the "
        "camera is not on the end effector and Eq. (11) does not apply."
        % (rig_id, chain_e.joint_names, chain_c.joint_names))

    rng = np.random.default_rng(SEED + hash(rig_id) % 1000)
    worst = 0.0
    for _ in range(5):
        q = rng.uniform(-0.4, 0.4, chain_e.dof)

        T_be, T_bc = chain_e.fk(q), chain_c.fk(q)
        T_ec = inv(T_be) @ T_bc

        # eye-in-hand means eT_c does not depend on q. Assert it rather than
        # assume it: if a movable joint sat between tool0 and the camera, every
        # equation below would be quietly wrong.
        q2 = q + rng.uniform(-0.2, 0.2, chain_e.dof)
        T_ec2 = inv(chain_e.fk(q2)) @ chain_c.fk(q2)
        assert np.max(np.abs(T_ec - T_ec2)) < 1e-9, (
            "%s: eT_c changes with q (max delta %.3e) — the camera is not "
            "rigidly attached to tool0"
            % (rig_id, float(np.max(np.abs(T_ec - T_ec2)))))

        P_world = visible_world_points(rng, T_bc, 4, z_lo=0.25, z_hi=1.2)

        def s_of_q(qq):
            T = chain_c.fk(qq)
            return np.array([project_pixels(to_camera(T, P), K)
                             for P in P_world]).ravel()

        num = numeric_ds_dq(s_of_q, q)

        P_cam = np.array([to_camera(T_bc, P) for P in P_world])
        uv = np.array([project_pixels(P, K) for P in P_cam])
        L_s = stack_interaction_matrix(uv, P_cam[:, 2], K)
        ana, W = feature_jacobian_eye_in_hand(L_s, cV_from_eTc(T_ec),
                                              chain_e.jacobian_ee(q))

        assert W.shape == (6, dof)
        worst = max(worst, rel_error(num, ana))

    assert worst < REL_TOL, (
        "T2 FAILED on %s: relative error %.3e > tol %.3e over 5 poses"
        % (rig_id, worst, REL_TOL))


@pytest.mark.parametrize("rig_id,args,base,ee,dof",
                         RIGS, ids=[r[0] for r in RIGS])
def test_t2_rank_of_W_bounds_the_task(rig_id, args, base, ee, dof):
    """rank(W) <= min(6, n), and n < 6 means the camera twist is constrained.

    Not a correctness check — a REPORTABLE one. MATH_SPEC 3.2's local-minimum
    argument turns on rank(L_s W), and on potato_arm the mapping cannot span
    all six camera DOF because there are only five joints. That has to be
    stated in the paper, not discovered by a reviewer (DESIGN_DECISIONS D-08).
    """
    urdf = _xacro(args)
    if urdf is None:
        pytest.skip(_skip_reason(args))

    chain_e = SerialChain.from_urdf(urdf, base, ee)
    chain_c = SerialChain.from_urdf(urdf, base,
                                    "gemini305_left_camera_optical_frame")
    rng = np.random.default_rng(SEED + 3)
    q = rng.uniform(-0.4, 0.4, chain_e.dof)
    T_ec = inv(chain_e.fk(q)) @ chain_c.fk(q)
    W = cV_from_eTc(T_ec) @ chain_e.jacobian_ee(q)

    r = np.linalg.matrix_rank(W, tol=1e-9)
    assert r <= min(6, dof)
    assert r == dof, (
        "%s: W has rank %d at a generic pose but the arm has %d joints — the "
        "chain is singular where it should not be, or a Jacobian column is "
        "zero" % (rig_id, r, dof))
