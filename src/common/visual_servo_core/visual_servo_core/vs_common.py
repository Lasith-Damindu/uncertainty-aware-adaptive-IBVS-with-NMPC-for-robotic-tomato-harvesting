"""Shared machinery for the IBVS and PBVS controllers.

THE CENTRAL FACT, which shapes everything below:
camera_link's parent is elbow_y_link, so the camera is moved by exactly FOUR
joints - base_z, base_y, shoulder_y, elbow_y. wrist_rot sits BELOW the camera
in the chain and cannot move it at all; nor can the gripper. So the eye-in-hand
servo problem here is four actuators commanding a six-DOF camera pose, and only
four of those six DOF are controllable. Every Jacobian in this module has FOUR
columns, and both control laws are posed so they never ask for a camera motion
the arm cannot produce.

That is also why the classical "6-DOF PBVS pose error" is not used: two of its
six components would be uncontrollable, the pseudo-inverse would quietly trade
them off against the four real ones, and the result would converge to something
that is not the requested pose. For a near-spherical fruit the honest task is
3D position plus the tool's approach pitch - four numbers for four joints - and
that is what pbvs_node servos.

MOUNT HISTORY, 2026-08-12. The camera was moved to shoulder_y_link (the third
joint) and then moved back here, to the TOP of the fourth joint. The failed
experiment is worth keeping because it is a clean result:

  On shoulder_y_link only THREE joints moved the camera, so the IBVS image
  task became EXACTLY determined - three features (u, v, r) against three
  joints, with no null space left to steer the posture. MEASURED, at the pose
  the servo reported CONVERGED:

      base_y      +0.00005   limits [-2.3562,  0.0000]   AT the upper limit
      shoulder_y  +0.0724    limits [ 0.0000,  2.9322]   at the lower limit
      elbow_y     +1.5708    limits [-1.4923,  1.5708]   AT the upper limit

  and the open-loop advance then had nothing left to give:

      IBVS | FAIL | advance failed: stalled 0.041 m short (joint limit)

  Two joints saturated to null the image error. The cause was geometric: the
  camera sat ~0.29 m behind the jaw instead of 0.155 m, so centring a fruit in
  that lens demanded a far more extended arm. Back on elbow_y_link the fourth
  column returns, the task is one-redundant, and camera -> jaw is rigid again.

NAMING. arm_kin.py calls the three pitch joints base_x / shoulder_x / elbow_x;
the URDF and the ESP32 firmware call them base_y / shoulder_y / elbow_y. The
URDF names are the wire protocol, so they are what ROS topics use here, and
JOINT_ORDER below is the single place the two vocabularies meet.
"""
import os

import numpy as np
import yaml

from potato_arm_kinematics import arm_kin as K

# THE FIVE joints that move the camera, in the order every message uses.
#
# It was four until 2026-08-15, when the camera moved from elbow_y_link to
# wrist_rot_link (the 5th servo's link). wrist_rot is now BETWEEN the base and
# the camera, so it moves the image and belongs in the servo loop.
JOINT_ORDER = ["base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot"]
# The four that arm_kin models: it is a 4-DOF POSITIONING chain, and wrist_rot
# is a roll about the tool axis that does not move the jaw. Every call into
# arm_kin takes q[:4]; only the camera sees all five.
ARM_JOINTS = JOINT_ORDER[:4]
ARM_GROUP = list(JOINT_ORDER)


def joint_vocabulary_error(names, expected=None):
    """Why a /joint_states message cannot be used, or None if it can.

    `expected` is the arm's resolved joint list, from
    `joint_spec.resolve()` -- the controller's own `joints` parameter, in the
    order it expects its command vector (D-16, Option B, phase 2). It defaults
    to JOINT_ORDER so a caller that has not been ported yet keeps the old
    behaviour exactly; passing it is what makes this guard arm-agnostic.

    SAY WHAT IS MISSING. Every node in the servo/grasp stack indexes
    /joint_states by JOINT_ORDER and returns from its callback when a name is
    absent. That guard is correct -- a partial vector must not be used -- but
    returning in SILENCE is indistinguishable from a healthy node with nothing
    to do, and it is how `arm:=generic6r` presents: the scene comes up, every
    controller reaches `active`, and home_pose_node, pbvs_node and
    grasp_sequencer_node then wait forever having logged nothing at all.
    MEASURED 2026-08-22; it cost a full bring-up to localise.

    ibvs_node already announced this from its own tick (ROS2_PORT.md M-26).
    The other four did not, so `method:=pbvs` was completely silent. The text
    lives here so all of them say the same thing about the same fact.

    Returns a one-line string naming both vocabularies, or None on a match.
    """
    expected = list(JOINT_ORDER if expected is None else expected)
    have = set(names)
    missing = [j for j in expected if j not in have]
    if not missing:
        return None
    # Distinguish "a different arm entirely" from "this arm, one joint late".
    # They look the same in a list-vs-list message and have nothing else in
    # common: the first can never recover, the second usually recovers on the
    # next message.
    if len(missing) == len(expected):
        what = ("carries NONE of this arm's joints (expected %s, message "
                "offers %s) -- that is a different arm, not a late message"
                % (expected, sorted(have)))
    else:
        what = ("is missing %s of the expected %s (message offers %s)"
                % (missing, expected, sorted(have)))
    return ("/joint_states %s. This stack is written against the potato_arm "
            "(visual_servo_core.vs_common.JOINT_ORDER and "
            "potato_arm_kinematics.arm_kin, a closed-form solver for its link "
            "lengths), so an arm publishing other joint names cannot be driven "
            "by it -- see ua_ibvs_sim.scene_geometry.check_pick_place."
            % what)

# Tighter of arm_kin.JOINT_BOUNDS (planner envelope) and the URDF <limit>
# tags (physical servo travel). They disagree in both directions, so using
# either alone lets the servo drive into a stop it did not know about.
# URDF_LIMITS is READ from potato_arm.urdf.xacro (readiness T1.6); it used to be
# a hand copy here and a third copy in ua_ibvs_sim.approach_pose. arm_kin's
# tighter bounds are a deliberate planner/IK preference (user decision
# 2026-10-29), not the arm's travel.
from visual_servo_core import urdf_limits as _urdf_limits  # noqa: E402
URDF_LIMITS = np.array(_urdf_limits.bounds(JOINT_ORDER))
# arm_kin only bounds the four positioning joints, so the tighter-of-the-two
# rule applies to those; wrist_rot has no arm_kin opinion and takes the URDF
# travel directly. NOTHING HERE WIDENS A LIMIT -- the 5th row is new because
# the joint is new to this loop, not because a bound was relaxed.
LIMITS = np.vstack([
    np.stack([np.maximum(K.JOINT_BOUNDS[:, 0], URDF_LIMITS[:4, 0]),
              np.minimum(K.JOINT_BOUNDS[:, 1], URDF_LIMITS[:4, 1])], axis=1),
    URDF_LIMITS[4:],
])

# ---------------------------------------------------------------------------
# THE HAND-EYE TRANSFORM, 5_T_c, loaded from config/hand_eye.yaml.
#
# It used to be three hard-coded copies (here, the URDF, and a prose paragraph
# in RUNNING.md) with nothing forcing them to agree. It is now ONE file that
# both this module and the URDF are checked against, so a recalibration is a
# text edit and a relaunch rather than a rebuild.
#
# The mount is on wrist_rot_link, the 5th servo's link. rpy (0, -pi/2, 0) puts
# the camera's viewing axis on wrist_rot_link's +z, which IS the tool axis --
# and that mapping survived the move from the elbow untouched, because
# wrist_rot rotates ABOUT z and z is the one direction its rotation fixes.
# ---------------------------------------------------------------------------
def _hand_eye_candidates():
    """Where config/hand_eye.yaml may be, most authoritative first.

    POTATO_ARM_HAND_EYE overrides everything, which is how a recalibration is
    tried without editing the installed file. Then the INSTALLED share
    directory, then the source tree beside this module.

    The file moved with this module during the ROS 2 port: under ROS 1 it lived
    in potato_arm_sim/config, which meant the hand-eye transform could only be
    read by something that also depended on a simulator. It now sits with the
    one module that reads it. See docs/migration/ROS2_PORT.md M-10.
    """
    out = []
    env = os.environ.get("POTATO_ARM_HAND_EYE")
    if env:
        out.append(env)
    try:
        from ament_index_python.packages import get_package_share_directory
        out.append(os.path.join(
            get_package_share_directory("visual_servo_core"), "config",
            "hand_eye.yaml"))
    except Exception:                                    # noqa: BLE001
        pass
    # .../visual_servo_core/visual_servo_core/vs_common.py -> package root
    out.append(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config", "hand_eye.yaml"))
    return out


HAND_EYE_YAML = next((p for p in _hand_eye_candidates() if os.path.isfile(p)),
                     _hand_eye_candidates()[-1])


def load_hand_eye(path=None):
    """Read 5_T_c. Raises rather than falling back on a guess: a silently
    wrong hand-eye transform makes every 3D estimate wrong by a fixed offset,
    which is exactly the failure that looks like a controller bug.

    The error names every location that was tried, because "which copy did
    this run read" is precisely the question a wrong offset raises."""
    if path is None:
        tried = _hand_eye_candidates()
        for cand in tried:
            if os.path.isfile(cand):
                path = cand
                break
        else:
            raise FileNotFoundError(
                "hand_eye.yaml not found. Tried, in order: %s. Set "
                "POTATO_ARM_HAND_EYE to point at it, or source the "
                "workspace's install/setup.bash." % ", ".join(tried))
    with open(path) as fh:
        d = yaml.safe_load(fh)["hand_eye"]
    return d


# ---------------------------------------------------------------------------
# THE CAMERA ITSELF, an Orbbec Gemini 305, from potato_arm_description's
# config/gemini305.yaml. hand_eye.yaml says WHERE the camera is bolted;
# gemini305.yaml says WHAT is bolted there (housing size, stereo baseline).
# They were one file while the housing numbers were a measurement of this
# bracket; they are a vendor spec now, and a spec read in one place cannot
# drift from the URDF that reads the same file. See DESIGN_DECISIONS D-55.
# ---------------------------------------------------------------------------
def _camera_spec_candidates():
    """Where gemini305.yaml may be: GEMINI305_SPEC, the INSTALLED
    potato_arm_description share, then the source tree beside this package."""
    out = []
    env = os.environ.get("GEMINI305_SPEC")
    if env:
        out.append(env)
    try:
        from ament_index_python.packages import get_package_share_directory
        out.append(os.path.join(
            get_package_share_directory("potato_arm_description"), "config",
            "gemini305.yaml"))
    except Exception:                                    # noqa: BLE001
        pass
    # .../common/visual_servo_core/visual_servo_core/vs_common.py -> src/
    out.append(os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sim",
        "potato_arm_description", "config", "gemini305.yaml")))
    return out


def load_camera_spec(path=None):
    """The `gemini305:` block. Raises, naming every location tried."""
    if path is None:
        tried = _camera_spec_candidates()
        path = next((c for c in tried if os.path.isfile(c)), None)
        if path is None:
            raise FileNotFoundError(
                "gemini305.yaml not found. Tried, in order: %s. Set "
                "GEMINI305_SPEC or source install/setup.bash." % ", ".join(tried))
    with open(path) as fh:
        return yaml.safe_load(fh)["gemini305"]


_HE = load_hand_eye()
_CAM = load_camera_spec()
CAM_PARENT_LINK = _HE["parent_link"]
CAM_OFF = np.array(_HE["translation"], dtype=float)
CAM_RPY = np.array(_HE["rotation_rpy"], dtype=float)
CAM_PITCH = float(CAM_RPY[1])   # the only non-zero component on this mount
# camera_link axes: x = optical depth, y = width (the stereo axis), z = height.
CAM_BOX_SPEC = np.array([_CAM["housing"]["depth_m"], _CAM["housing"]["width_m"],
                         _CAM["housing"]["height_m"]], dtype=float)

# wrist_rot's own placement, from potato_arm.urdf.xacro:
#   <joint name="wrist_rot"> origin xyz (ROLL_OFF_X, 0, ROLL_OFF_Z), axis 0 0 1
# i.e. wrist_rot_link's origin sits here in elbow_y_link, and the joint spins
# about the tool axis. This is what makes the camera chain five joints long.
ROLL_OFF = np.array([-0.0129, 0.0, 0.0154])
ROLL_AXIS = np.array([0.0, 0.0, 1.0])

# NOTE, kept from the shoulder-mount experiment: on THIS mount the camera
# looks straight down the tool axis, so the jaw is in frame at every pose by
# construction. jaw_in_view() below therefore returns True everywhere here; it
# is retained because it is what detects the problem if the mount moves again.
# The Gemini 305's colour stream IS its left imager and its depth is registered
# to it, so every projection here is done from the left eye: half the stereo
# baseline along camera_link +y. DERIVED from gemini305.yaml, never restated.
#
# ON THE WRIST MOUNT THIS IS WHAT COUPLES ROLL INTO THE IMAGE. The eye is off
# the roll axis, so spinning wrist_rot sweeps it around a circle of this
# radius, and the coupling is linear in it. Earlier cameras on this bracket put
# the eye 60 mm and then 30 mm off axis; the 305 puts it 9 mm off, so every
# roll-coupling pixel figure measured before D-55 scales by 0.009/0.030 at
# best. That is a PREDICTION, not a re-measurement. If this were zero the
# coupling would vanish. See roll_image_disturbance().
CAM_EYE_Y = float(_CAM["baseline_m"]) / 2.0
MOUNT_CLEARANCE = 0.015     # kept for diagnostics; see cam_bar_hits_mount
CAM_BOX = CAM_BOX_SPEC
# DERIVED, NOT A LITERAL, since the housing became halvable (D-28). camera_link's
# origin is the CENTRE OF THE FRONT FACE, so the body's centroid sits half a
# depth behind it. This used to read -0.016 and would have silently stayed
# there when the depth went 0.032 -> 0.016.
CAM_COL_OFF = np.array([-CAM_BOX[0] / 2.0, 0.0, 0.0])

# WHAT THE CAMERA BAR CAN ACTUALLY HIT, in base_link coordinates.
#
# This used to be modelled as an infinite plane: any bar corner below
# z = MOUNT_CLEARANCE was refused. That is wrong for this rig and it cost a
# whole class of grasps. The arm stands on a 0.14 x 0.14 m pedestal (see
# worlds/tomato_grasp.world) whose top face IS base_link z = 0. Everything
# outside that column, at any depth, is open air - the pedestal is a post,
# not a table.
#
# base_link's own 0.058 m collision cylinder (which rises to z = 0.055) is
# deliberately NOT included. arm_gazebo.xacro sets <selfCollide>false</...>
# on the arm's links, so the camera bar cannot collide with the robot's own
# base in Gazebo, and modelling it here would refuse real grasps to prevent a
# collision the physics engine will never compute. It matters: at a typical
# pre-grasp the bar passes over the base axis at x 0.040..0.083 with its
# underside at z = 0.0637, i.e. ~9 mm above that cylinder - inside the keep-out
# margin, so including it refused every trial at the first step.
#
# MEASURED: on a fruit at base (0.30, -0.05, -0.04) the advance was refused
# with the lowest bar points at radius 0.138 m from the base axis, and a
# 343-point dense sample of the bar volume put ZERO points inside either the
# pedestal column or the base cylinder. The bar was clear by ~68 mm
# horizontally and the arm was stopped 13.9 mm short of a fruit it could reach.
# Low fruit (z <= -0.03) hit this on every trial; high fruit never did, which
# is why it looked pose-specific rather than systemic at first.
#
# The two obstacles are merged into ONE axis-aligned box, which is conservative
# because the cylinder's 0.058 m radius fits inside the pedestal's 0.07 m half
# width. Depth is finite only to keep the numbers bounded; anything that far
# down has already hit the post.
#
# NOTE FOR THE REAL ARM: there the arm stands on a TABLE, and table_link is
# coincident with base_link, so the infinite-plane model is the correct one -
# but this module is imported only by the sim nodes (ibvs_node, pbvs_node,
# grasp_sequencer, vs_experiment). Do not copy this box onto the hardware path.
MOUNT_BOX_HALF_XY = 0.070   # pedestal is 0.14 x 0.14 m
MOUNT_BOX_TOP_Z = 0.0       # its top face is base_link z = 0
MOUNT_BOX_BOTTOM_Z = -1.05  # the pedestal runs to the floor 1.0 m below
MOUNT_MARGIN = 0.010        # keep-out skin around the post


def _Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


R_ELBOW_CAM = _Ry(CAM_PITCH)           # camera_link axes in elbow_y_link

# camera_link -> optical frame: REP-103 puts the optical z forward, x right,
# y down. A Gazebo camera looks down camera_link +x with image right along
# camera_link -y and image down along camera_link -z, which is the same thing:
#
#     x_opt = -y_cam      y_opt = -z_cam      z_opt = +x_cam
#
# It is used as R_base_cam @ R_CAM_OPT, so its COLUMNS must be those three
# axes written in camera_link coordinates - a column is where an optical axis
# points, not what an optical axis is built from.
#
# This was previously the TRANSPOSE of the matrix below, i.e. the same three
# axes laid out as rows. Being orthonormal it stayed a valid rotation, so
# nothing raised and camera_pose's POSITION (which never touches it) still
# agreed with TF to 0.1 mm - the error was invisible except in the
# orientation. Verified against the live TF base_link -> camera_left_optical_
# frame: the old matrix produced z_opt where TF has x_opt, and negated the
# other two. camera_jacobian returns the camera Jacobian IN the optical frame
# for the interaction matrix to multiply, so that permutation fed IBVS a
# Jacobian in the wrong frame: commanded camera velocities came out along the
# wrong axes, the image error grew instead of shrinking, and the arm servoed
# the fruit out of frame and then sat reporting "no detection" until it timed
# out. PBVS never calls camera_jacobian - it servos jaw position and tool
# pitch - which is why only IBVS was affected.
R_CAM_OPT = np.array([[0.0, 0.0, 1.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0]])


def check_camera_matches_urdf(path=None):
    """Prove CAM_OFF / CAM_PITCH / the parent link still match the URDF.

    The mount is described twice - once in potato_arm.urdf.xacro, which is
    what Gazebo and TF use, and once here, which is what the control laws
    use. Nothing forces them to agree, and a silent disagreement between
    them is exactly the bug class that produced the R_CAM_OPT transpose:
    everything keeps running and the servo simply aims somewhere else.

    Returns a list of human-readable mismatches; empty means they agree.
    Pure text parsing, no ROS and no xacro needed, so it runs on a bare
    checkout. Exercised by test_camera_mount.py.
    """
    import os
    import re
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.normpath(os.path.join(
            here, "..", "..", "..", "potato_arm_description",
            "urdf", "potato_arm.urdf.xacro"))
    try:
        text = open(path).read()
    except IOError as exc:
        return ["could not read %s: %s" % (path, exc)]

    def prop(name):
        m = re.search(r'<xacro:property\s+name="%s"\s+value="([^"]+)"' % name,
                      text)
        return None if m is None else float(m.group(1))

    bad = []
    urdf_off = [prop("CAM_OFF_X"), prop("CAM_OFF_Y"), prop("CAM_OFF_Z")]
    if None in urdf_off:
        bad.append("CAM_OFF_{X,Y,Z} not all found in %s" % path)
    elif not np.allclose(urdf_off, CAM_OFF, atol=1e-9):
        bad.append("CAM_OFF %s here vs %s in the URDF"
                   % (list(CAM_OFF), urdf_off))

    pitch = prop("CAM_PITCH")
    if pitch is None:
        bad.append("CAM_PITCH not found in %s" % path)
    elif abs(pitch - CAM_PITCH) > 1e-6:   # URDF carries a rounded literal
        bad.append("CAM_PITCH %r here vs %r in the URDF" % (CAM_PITCH, pitch))

    # THE MOUNT IS A TWO-JOINT CHAIN SINCE 2026-08-24 (Phase 1):
    #     wrist_rot_link --camera_mount_joint--> camera_mount_link
    #                    --camera_attach_joint--> camera_link
    # so what has to agree with CAM_OFF is the COMPOSED transform, not any one
    # joint's origin. Both joints carry an axis-aligned translation and only
    # the second carries a rotation, which is what makes composing them here a
    # sum rather than a full homogeneous multiply.
    #
    # THIS CHECK WAS STALE BEFORE IT WAS EXTENDED, and that is worth recording
    # because it is the failure mode the function exists to catch. It asserted
    # the parent was `elbow_y_link` -- true until 2026-08-15, wrong for the
    # eleven days after it, and never noticed because the test that calls it
    # (test_camera_mount.py) did not exist. It now reads the expected parent
    # from hand_eye.yaml rather than carrying its own copy, so the two cannot
    # drift apart again.
    def joint_parent(name):
        m = re.search(r'<joint name="%s"[^>]*>(.*?)</joint>' % name, text,
                      re.S)
        if m is None:
            return None, None
        body = m.group(1)
        pm = re.search(r'<parent link="([^"]+)"', body)
        cm = re.search(r'<child link="([^"]+)"', body)
        return (pm.group(1) if pm else None), (cm.group(1) if cm else None)

    mount_parent, mount_child = joint_parent("camera_mount_joint")
    attach_parent, attach_child = joint_parent("camera_attach_joint")

    if mount_parent is None:
        bad.append("camera_mount_joint not found in %s" % path)
    elif mount_parent != CAM_PARENT_LINK:
        bad.append("camera_mount_joint parent is %r in the URDF, but "
                   "hand_eye.yaml says the camera hangs off %r"
                   % (mount_parent, CAM_PARENT_LINK))
    if mount_child != "camera_mount_link":
        bad.append("camera_mount_joint child is %r, expected "
                   "'camera_mount_link'" % (mount_child,))
    if attach_parent is None:
        bad.append("camera_attach_joint not found in %s" % path)
    elif attach_parent != "camera_mount_link":
        bad.append("camera_attach_joint parent is %r, expected "
                   "'camera_mount_link'" % (attach_parent,))
    if attach_child != "camera_link":
        bad.append("camera_attach_joint child is %r, expected 'camera_link'"
                   % (attach_child,))

    # The bracket splits CAM_OFF_X; the two halves must still sum to it.
    mount_off_x = prop("MOUNT_OFF_X")
    if mount_off_x is None:
        bad.append("MOUNT_OFF_X not found in %s" % path)
    elif urdf_off[0] is not None:
        # camera_mount_joint carries MOUNT_OFF_X, camera_attach_joint carries
        # the remainder. Their sum is what TF will actually produce.
        composed_x = mount_off_x + (urdf_off[0] - mount_off_x)
        if abs(composed_x - CAM_OFF[0]) > 1e-9:
            bad.append("the bracket chain composes to x = %.9f, but CAM_OFF "
                       "x is %.9f" % (composed_x, CAM_OFF[0]))
        # A bracket that does not touch the wrist face is a floating bracket.
        if mount_off_x <= urdf_off[0] or mount_off_x >= 0.0:
            bad.append("MOUNT_OFF_X %.4f is not between CAM_OFF_X %.4f and the "
                       "wrist origin; the bracket does not span the gap"
                       % (mount_off_x, urdf_off[0]))

    # The housing and the stereo baseline lie along the SAME axis, so a
    # baseline wider than the shell puts the eyes outside the camera (D-28
    # was that failure). Both now come from gemini305.yaml.
    if CAM_EYE_Y > CAM_BOX[1] / 2.0 + 1e-12:
        bad.append("baseline_m/2 = %.4f puts the eyes outside the housing's "
                   "+/-%.4f half-span (gemini305.yaml housing.width_m = %.4f)"
                   % (CAM_EYE_Y, CAM_BOX[1] / 2.0, CAM_BOX[1]))

    # NOT DESCRIBED TWICE ANY MORE. The URDF must DERIVE the housing box and
    # take its optical frames from gemini305.xacro, which reads the same
    # gemini305.yaml this module reads. A literal here is a second copy of a
    # vendor spec, and the check is that there is none.
    def raw(name):
        m = re.search(r'<xacro:property\s+name="%s"\s+value="([^"]+)"' % name,
                      text)
        return None if m is None else m.group(1).strip()

    if 'urdf/gemini305.xacro"' not in text:
        bad.append("%s does not include potato_arm_description/urdf/"
                   "gemini305.xacro, so its camera is not the spec'd one" % path)
    for name, want in (("CAM_BOX_X", "${G305_BOX_X}"),
                       ("CAM_BOX_Y", "${G305_BOX_Y}"),
                       ("CAM_BOX_Z", "${G305_BOX_Z}"),
                       ("CAM_MASS", "${G305_MASS}")):
        got = raw(name)
        if got != want:
            bad.append("%s is %r in the URDF, expected %r (derived from "
                       "gemini305.yaml, not restated)" % (name, got, want))
    if "gemini305_optical_frames" not in text:
        bad.append("the URDF's optical frames are not built by "
                   "gemini305_optical_frames, so they need not sit at the "
                   "spec'd baseline")
    return bad


def jaw_in_view(q, gripper_len=K.GRIPPER_LEN_DEFAULT, min_cos=0.0):
    """Is the jaw in front of the lens at this pose?

    min_cos = 0.0 asks only that the jaw be in the forward half space;
    0.5 asks for it to be within 60 deg of the optical axis.
    """
    R_opt, p_cam = camera_pose(q)
    d = K.jaw_position(np.asarray(q, float)[:4], gripper_len) - p_cam
    n = np.linalg.norm(d)
    if n < 1e-9:
        return True
    return bool(R_opt[:, 2] @ (d / n) > min_cos)


def shoulder_pose(q):
    """(R, p) of shoulder_y_link in base_link - the camera's parent frame.

    Only q[0:3] are read. Passing the full four-vector is fine and is what
    every caller does; the fourth entry is ignored because elbow_y is below
    the camera in the chain.
    """
    T = K.fkine_upto(np.asarray(q, float)[:4], 3)
    return T[:3, :3], T[:3, 3]


def _Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrist_rot_pose(q):
    """(R, p) of wrist_rot_link in base_link, for q[0:5].

    THE FIFTH LINK IN THE CHAIN, and the reason this function exists.
    arm_kin models four joints, because it is a POSITIONING chain and
    wrist_rot is a roll about the tool axis that does not move the jaw. The
    CAMERA, however, is now bolted to wrist_rot_link, so its pose does depend
    on q5 and something has to apply that last rotation. Doing it here rather
    than extending arm_kin.TRANS/AXES keeps the hardware IK -- which
    potato_arm_bringup shares -- byte-identical.
    """
    q = np.asarray(q, float)
    T = K.fkine(q[:4])
    R_elbow, p_elbow = T[:3, :3], T[:3, 3]
    q5 = q[4] if q.size > 4 else 0.0
    p_wrist = p_elbow + R_elbow @ ROLL_OFF
    R_wrist = R_elbow @ _Rz(q5)
    return R_wrist, p_wrist


def camera_pose(q):
    """(R, p) of the LEFT-EYE OPTICAL frame in base_link, for joints q[0:5].

    Was q[0:4] while the camera lived on elbow_y_link. It takes five now, and
    passing a 4-vector is treated as q5 = 0 so old call sites degrade to the
    home roll rather than raising -- but they are then WRONG whenever the
    wrist is rolled, which is why every caller in this package was updated.
    """
    R_wrist, p_wrist = wrist_rot_pose(q)
    R_base_cam = R_wrist @ R_ELBOW_CAM
    p_cam = p_wrist + R_wrist @ CAM_OFF + R_base_cam @ np.array(
        [0.0, CAM_EYE_Y, 0.0])
    return R_base_cam @ R_CAM_OPT, p_cam


def cam_to_jaw_vec(q, gripper_len=K.GRIPPER_LEN_DEFAULT):
    """Vector from the camera's optical origin to the jaw centre, base frame.

    THIS REPLACES THE OLD FIXED ~cam_to_jaw_m SCALAR. With the camera on
    shoulder_y_link, elbow_y lies between it and the jaw, so this is a
    function of the pose: at the sim home pose it is 0.289 m, and swinging
    elbow_y across its travel moves it by tens of millimetres. Using one
    constant puts the pre-grasp goal that far out at every other pose.
    """
    _, p_cam = camera_pose(q)
    return K.jaw_position(np.asarray(q, float)[:4], gripper_len) - p_cam


def cam_to_jaw_dist(q, gripper_len=K.GRIPPER_LEN_DEFAULT):
    """Scalar camera -> jaw distance at this pose. See cam_to_jaw_vec."""
    return float(np.linalg.norm(cam_to_jaw_vec(q, gripper_len)))


def camera_jacobian(q):
    """6x5 Jacobian of the camera OPTICAL frame, expressed IN that frame.

    6x4 UNTIL 2026-08-15. The camera moved from elbow_y_link to
    wrist_rot_link, which put wrist_rot between the base and the camera, so
    q5 now moves the image and gets a column.

    Built from arm_kin.jacob_wrist (the wrist frame, in base coordinates) for
    the first four columns, shifting the linear part out to the camera origin:

        v_cam = v_wrist + w_wrist x r        r = wrist origin -> camera
        w_cam = w_wrist

    The FIFTH column is written directly, because arm_kin does not model
    wrist_rot at all. For a revolute joint with unit axis a through a point
    p_j, acting on a point p:

        v = a x (p - p_j)        w = a

    with a = R_elbow @ [0,0,1] (the URDF axis, in elbow_y_link) and
    p_j = p_elbow + R_elbow @ ROLL_OFF.

    Returning it in the optical frame is what lets the interaction matrix -
    which is written in optical-frame coordinates - multiply straight through.

    WHAT THE FIFTH COLUMN ACTUALLY DOES. wrist_rot spins the camera about the
    tool axis, and the optical axis is the tool axis, so it contributes almost
    pure ROLL about the line of sight - plus a small translation, because the
    left eye sits CAM_EYE_Y off that axis. That translation is the whole roll
    coupling; it is not a modelling artefact and it does not cancel.
    """
    qq = np.asarray(q, float)
    q4 = qq[:4]
    Jw = K.jacob_wrist(q4)                   # 6x4, base frame, wrist origin
    T = K.fkine(q4)
    R_elbow, p_wrist = T[:3, :3], T[:3, 3]
    R_opt, p_cam = camera_pose(qq)

    J = np.zeros((6, 5))
    r = p_cam - p_wrist                      # wrist origin -> camera origin
    for i in range(4):
        w = Jw[3:, i]
        J[:3, i] = Jw[:3, i] + np.cross(w, r)
        J[3:, i] = w

    a = R_elbow @ ROLL_AXIS                  # roll axis, base frame
    p_j = p_wrist + R_elbow @ ROLL_OFF       # a point on it
    J[:3, 4] = np.cross(a, p_cam - p_j)
    J[3:, 4] = a

    Rt = R_opt.T
    return np.vstack([Rt @ J[:3, :], Rt @ J[3:, :]])


def roll_image_disturbance(q, uv, Z, K_mat, dq5):
    """Pixel motion that a wrist-roll of dq5 will induce, at feature (u, v).

    THE FEED-FORWARD TERM. With the camera on wrist_rot_link, commanding a
    grasp roll moves the image. That motion is entirely predictable - q5 is
    measured, not estimated - so it is subtracted from the feature error
    before the control law sees it, instead of being left for the integrator
    to chase.

    Returns (du, dv) in pixels. Sign convention matches the feature error
    e = measured - goal, so callers subtract this from e.
    """
    J = camera_jacobian(q)
    L = interaction_matrix_point(uv[0], uv[1], Z, K_mat)   # 2x6
    return (L @ J[:, 4]) * float(dq5)


def manipulability(Js):
    """(w, sigma_min, cond) for a feature Jacobian Js = L @ J.

    w = sqrt(det(Js Js^T)) is the usual Yoshikawa index. NOTE THE UNITS: L is
    in pixels per metre, so w here is ~1e6, not O(1). A threshold has to be
    set in these units. sigma_min is better behaved for that purpose and is
    what the servo laws actually gate on -- it is the gain of the worst-
    conditioned task direction, in px per rad, and it says directly how hard
    the arm has to work to move the feature that way.
    """
    Js = np.asarray(Js, float)
    s = np.linalg.svd(Js, compute_uv=False)
    gram = Js @ Js.T
    w = float(np.sqrt(max(np.linalg.det(gram), 0.0)))
    cond = float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")
    return w, float(s[-1]), cond


def null_space_projector(Js, damping):
    """I - Js^+ Js, for a damped pseudo-inverse.

    The image task is 3 features against 5 joints, so this projector has rank
    2: there are two joint-space directions that move the arm without moving
    the image. That is where the grasp-roll task goes.
    """
    Jp = damped_pinv(Js, damping)
    return np.eye(Js.shape[1]) - Jp @ Js


def interaction_matrix_point(u, v, Z, K_mat):
    """2x6 image-Jacobian for one image point, in the camera optical frame.

    Standard form in NORMALISED coordinates x=(u-cx)/fx, y=(v-cy)/fy:

        [ -1/Z    0    x/Z     xy     -(1+x^2)   y ]
        [   0   -1/Z   y/Z   1+y^2      -xy     -x ]

    then scaled by fx, fy to give pixel velocities, which is what the error is
    measured in.
    """
    fx, fy = K_mat[0, 0], K_mat[1, 1]
    cx, cy = K_mat[0, 2], K_mat[1, 2]
    x = (u - cx) / fx
    y = (v - cy) / fy
    L = np.array([
        [-1.0 / Z, 0.0, x / Z, x * y, -(1.0 + x * x), y],
        [0.0, -1.0 / Z, y / Z, 1.0 + y * y, -x * y, -x]])
    return np.diag([fx, fy]) @ L


def interaction_matrix_area(u, v, Z, r_px, K_mat):
    """1x6 row for the apparent RADIUS of a sphere, in pixels.

    A sphere of true radius R at depth Z images with radius r = fx*R/Z, so
    dr/dt = -(fx*R/Z^2) dZ/dt = -(r/Z) * Z_dot. That single row is what gives
    IBVS control of RANGE, and it is why IBVS here needs no depth sensor at all
    - see estimate_depth_from_radius.

    Z_dot must be expressed in the SAME convention as
    interaction_matrix_point, i.e. the point moves as P_dot = -v - omega x P
    for a camera moving with (v, omega). That gives

        Z_dot = -v_z - omega_x*y*Z + omega_y*x*Z

    and therefore

        r_dot = -(r/Z) * Z_dot = +(r/Z)*v_z + r*y*omega_x - r*x*omega_y

    so the row is [0, 0, +r/Z, +r*y, -r*x, 0].

    ALL THREE TERMS WERE PREVIOUSLY NEGATED, from substituting Z_dot = +v_z
    instead of -v_z. Measured against Gazebo by central-differencing each joint
    at the home pose (see the header of jac_check in the notes): the u and v
    rows of L@J matched the model to within 4%, while the radius row came out
    [-12.5, +10.0, 0.0, -5.0] against a model of [+7.5, -4.4, +2.2, -0.6] -
    opposite in sign on both significant entries. Only IBVS uses this row
    (pbvs_node never calls it), which is exactly why IBVS drove the fruit out
    of frame and saturated shoulder_y while PBVS closed to 8 mm.
    """
    fx = K_mat[0, 0]
    cx, cy = K_mat[0, 2], K_mat[1, 2]
    x = (u - cx) / fx
    y = (v - cy) / K_mat[1, 1]
    return np.array([[0.0, 0.0, r_px / Z,
                      r_px * y, -r_px * x, 0.0]])


def estimate_depth_from_radius(r_px, K_mat, fruit_radius_m):
    """Depth of a sphere of KNOWN radius from its apparent radius.

    r_px = fx * R / Z  =>  Z = fx * R / r_px.

    This is what lets IBVS keep ranging where stereo cannot. Stereo depth
    stops at the camera's operating floor (gemini305.yaml
    range.operating_min_m, 4 cm on the Gemini 305) and fails on gaps the
    matcher cannot fill, while the image keeps working and a tomato's size is
    known a priori, so the interaction matrix can be evaluated from the image
    alone. It costs an assumption PBVS does not make - that every fruit is the
    nominal size - and the experiment reports the error that assumption causes.
    """
    r_px = max(float(r_px), 1e-3)
    return float(K_mat[0, 0] * fruit_radius_m / r_px)


def damped_pinv(J, damping):
    """Levenberg-Marquardt pseudo-inverse: J^T (J J^T + k^2 I)^-1.

    Plain lstsq blows up near the singular postures this arm has plenty of -
    the elbow straight, or the target on the yaw axis where base_z loses all
    authority. Damping trades a little tracking accuracy for a bounded command,
    which is the right trade when the alternative is a joint slamming into its
    stop."""
    JJt = J @ J.T
    n = JJt.shape[0]
    return J.T @ np.linalg.inv(JJt + (damping ** 2) * np.eye(n))


def cam_bar_pose(q):
    """(centre, rotation) of the camera housing's collision box in the base frame.

    The housing box is gemini305.yaml's (CAM_BOX). The guard exists because
    base_y and shoulder_y can carry the camera over the pedestal; the
    function keeps its historical "bar" name because callers use it."""
    q = np.asarray(q, float)[:4]
    T = K.fkine(q)
    R_base_elbow, p_elbow = T[:3, :3], T[:3, 3]
    R_cam = R_base_elbow @ R_ELBOW_CAM
    centre = p_elbow + R_base_elbow @ CAM_OFF + R_cam @ CAM_COL_OFF
    return centre, R_cam


def cam_bar_min_z(q):
    """Lowest point of the camera housing's collision box in the base frame.

    DIAGNOSTIC ONLY. This is no longer the gate on a command: being below
    z = 0 is not by itself a collision on this rig, because the arm stands on
    a 0.14 m post rather than a table. Use cam_bar_hits_mount for the gate.
    """
    centre, R_cam = cam_bar_pose(q)
    zs = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                zs.append((centre + R_cam @ (np.array([sx, sy, sz]) * CAM_BOX))[2])
    return float(min(zs))


def _obb_hits_aabb(c_obb, R_obb, e_obb, c_box, e_box):
    """Exact separating-axis test between an oriented box and an axis-aligned one.

    Boxes are convex, so they are disjoint iff some axis separates them, and
    for two boxes it is enough to test 15 candidates: the 3 face normals of
    each, plus the 9 pairwise cross products of their edge directions. Corner
    sampling was rejected as the test here - a long thin bar can straddle a
    post with every corner outside it.
    """
    axes = [np.eye(3)[i] for i in range(3)]
    axes += [R_obb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            a = np.cross(np.eye(3)[i], R_obb[:, j])
            n = np.linalg.norm(a)
            if n > 1e-9:
                axes.append(a / n)
    d = c_obb - c_box
    for a in axes:
        ra = float(np.dot(np.abs(a), e_box))
        rb = float(sum(e_obb[i] * abs(np.dot(a, R_obb[:, i])) for i in range(3)))
        if abs(float(np.dot(a, d))) > ra + rb:
            return False        # this axis separates them
    return True


def cam_bar_hits_mount(q):
    """Does the camera housing intersect the pedestal / base column at joints q?

    Replaces the old "any corner below MOUNT_CLEARANCE" rule, which modelled an
    infinite floor the sim does not have and refused reachable low fruit while
    the bar was 68 mm clear of the post horizontally. See MOUNT_BOX_* above.
    """
    centre, R_cam = cam_bar_pose(q)
    e_obb = 0.5 * CAM_BOX + MOUNT_MARGIN
    half_z = 0.5 * (MOUNT_BOX_TOP_Z - MOUNT_BOX_BOTTOM_Z)
    c_box = np.array([0.0, 0.0, MOUNT_BOX_BOTTOM_Z + half_z])
    e_box = np.array([MOUNT_BOX_HALF_XY, MOUNT_BOX_HALF_XY, half_z])
    return _obb_hits_aabb(centre, R_cam, e_obb, c_box, e_box)


def clamp_to_limits(q, n=None):
    """Clamp into the effective limits. n selects how many joints to clamp,
    so a 4-joint caller and a 5-joint caller share one table."""
    q = np.asarray(q, float).copy()
    n = q.size if n is None else n
    return np.clip(q, LIMITS[:n, 0], LIMITS[:n, 1])


def limit_weights(q, dq, margin, zone, limits=None):
    """Implements Eq. (15a): per-joint weights in [0, 1] that fade out a joint
    moving INTO a limit (D-68).

    A joint further than `margin + zone` from the limit it is heading for, or
    moving away from its limits, keeps weight 1; inside the zone the weight
    falls linearly to 0 at `margin` from the limit. zone <= 0 = all ones.
    """
    dq = np.asarray(dq, float)
    q = np.asarray(q, float)
    w = np.ones(dq.size)
    if zone <= 0.0:
        return w
    lim = LIMITS if limits is None else np.asarray(limits, float)
    for i in range(min(dq.size, len(lim))):
        if dq[i] > 0.0:
            gap = lim[i, 1] - margin - q[i]
        elif dq[i] < 0.0:
            gap = q[i] - (lim[i, 0] + margin)
        else:
            continue
        w[i] = float(np.clip(gap / zone, 0.0, 1.0))
    return w


def weighted_damped_pinv(J, w, damping):
    """Implements Eq. (15b): W J^T (J W J^T + k^2 I)^-1, damped_pinv with joint i scaled by w[i]
    (w = 0 removes the joint from the task, the others take its share)."""
    W = np.diag(np.asarray(w, float))
    JW = J @ W
    n = J.shape[0]
    return W @ J.T @ np.linalg.inv(JW @ J.T + (damping ** 2) * np.eye(n))


def limit_avoiding_pinv(J, rhs, q, damping, margin, zone, limits=None):
    """Implements Eq. (15a)+(15b), D-68. (pinv, w): the damped inverse for
    J dq = rhs with joints that would drive into a limit faded out.

    WHY. DART 6.12 (Fortress) loses a velocity-commanded joint at its position
    limit (gz-sim #1684), and a redundant servo left to itself parks the
    shoulder there: T3/S38 and the 2026-11-02 greenhouse runs measured
    shoulder_y pinned at 2.932 with the IBVS then NEAR-SINGULAR and holding.
    command_out's joint_limit_margin_rad only clips the command, so the task
    stalls; fading the joint out of the inverse lets the other joints carry
    the motion instead. Two passes: the weights follow the direction of the
    unweighted step, then that of the reweighted one.
    """
    Jp = damped_pinv(J, damping)
    w = np.ones(J.shape[1])
    if zone <= 0.0:
        return Jp, w
    dq = Jp @ rhs
    for _ in range(2):
        w_new = limit_weights(q, dq, margin, zone, limits)
        w = np.minimum(w, w_new)
        if np.all(w >= 1.0):
            break
        Jp = weighted_damped_pinv(J, w, damping)
        dq = Jp @ rhs
    return Jp, w


def standoff_witness(p, standoff_m, joint_margin_rad, prefer_q=None,
                     gripper_len=None, elbow_min=None, base_z_range=None,
                     camera_z_min=None):
    """(q_grasp, q_standoff, pitch_deg) or None (D-70, D-71).

    At one tool pitch, the grasp pose (jaw on p) and the standoff pose (jaw
    standoff_m short of p along the tool axis) must both solve with every
    positioning joint at least joint_margin_rad inside LIMITS. At the standoff
    pose the fruit lies on the servo's goal ray by construction (the jaw, the
    tool axis and p share the base-yaw plane), so jaw + standoff * tool_axis
    = p exactly. Pitch preference: nearest prefer_q (least joint travel) when
    given, otherwise nearest straight down, as K.ik_best_pitch.

    elbow_min: both poses must have elbow_y >= this (D-74: a negative elbow
    turned the wrist camera onto the arm's own body; MEASURED run 6, no fruit
    in view). base_z_range: (lo, hi) both poses must keep base_z inside
    (D-74: the scene blocked base_z past +0.084 rad from home).
    camera_z_min: the standoff pose's camera optical origin (wrist roll 0)
    must sit at least this high in base_link (D-75: at 0.101/0.123 m the
    camera saw only a grey surface or the arm itself; 0.157 at home and
    0.184 on the pose that reached the grasp saw the fruit).
    """
    gl = K.GRIPPER_LEN_DEFAULT if gripper_len is None else gripper_len
    p = np.asarray(p, float)
    lo = LIMITS[:4, 0] + joint_margin_rad
    hi = LIMITS[:4, 1] - joint_margin_rad
    best = None
    for sd in range(-180, 181, 2):
        qg, _ = K.ik(p, np.radians(sd), gl)
        if qg is None or np.any(qg < lo) or np.any(qg > hi):
            continue
        ps = p - standoff_m * K.tool_axis(qg)
        qs, _ = K.ik(ps, np.radians(sd), gl)
        if qs is None or np.any(qs < lo) or np.any(qs > hi):
            continue
        if elbow_min is not None and (qg[3] < elbow_min or qs[3] < elbow_min):
            continue
        if base_z_range is not None and not all(
                base_z_range[0] <= q[0] <= base_z_range[1] for q in (qg, qs)):
            continue
        if camera_z_min is not None and camera_pose(np.append(qs, 0.0))[1][2] < camera_z_min:
            continue
        if prefer_q is not None:
            cost = float(np.max(np.abs(qs - np.asarray(prefer_q, float)[:4])))
        else:
            cost = min(abs(sd - 180), abs(sd + 180))
        if best is None or cost < best[0]:
            best = (cost, qg, qs, sd)
    return None if best is None else best[1:]


def safe_step(q_now, dq, max_step):
    """Apply dq to q_now with the guards every servo tick needs.

    Caps the per-tick joint step (an unbounded first command after a detection
    glitch is the classic way to throw a small arm across its workspace),
    clamps into the effective limits, and refuses a step that would drive the
    camera bar into the pedestal the arm stands on. Returns (q_new, ok, why).

    FIVE JOINTS SINCE 2026-08-15. dq used to be 4-long, because wrist_rot was
    below the camera and could not affect the image. It is now in the chain,
    so the step, the clamp and the limit check all cover it. The width is
    taken from dq rather than hardcoded, so a caller that still drives four
    joints keeps working and simply leaves the roll alone.
    """
    dq = np.asarray(dq, float)
    m = dq.size
    n = np.max(np.abs(dq)) if m else 0.0
    if n > max_step:
        dq = dq * (max_step / n)
    q_new = clamp_to_limits(np.asarray(q_now, float)[:m] + dq, m)
    if cam_bar_hits_mount(q_new):
        return np.asarray(q_now, float)[:m], False, \
            "camera bar would hit the pedestal"
    return q_new, True, "ok"


def tool_pitch(q):
    """Sigma = base_y + shoulder_y + elbow_y, per arm_kin's docstring."""
    q = np.asarray(q, float)
    return float(q[1] + q[2] + q[3])
