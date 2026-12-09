#!/usr/bin/env python3
"""The check that potato_arm.urdf.xacro and hand_eye.yaml still agree.

THIS FILE DID NOT EXIST UNTIL 2026-08-24, and three other files said it did.
`potato_arm.urdf.xacro`, `hand_eye.yaml` and `potato_arm_gazebo.xacro` all
name it as the thing that stops the mount being described twice and drifting.
Nothing did. The drift duly happened and sat there: `check_camera_matches_urdf`
asserted the camera hung off `elbow_y_link` for eleven days after the mount
moved to `wrist_rot_link`, and no run ever called it.

So this is not a new test for new code. It is the test the existing comments
promised, written against the mount as it is now: a two-joint bracket chain
whose COMPOSED transform must still equal the single transform the control
laws use.

    wrist_rot_link --camera_mount_joint--> camera_mount_link
                   --camera_attach_joint--> camera_link
                   --camera_optical_joint--> camera_optical_frame

Pure text parsing plus numpy. No ROS, no xacro, no simulator, so it runs on a
bare checkout and in CI.
"""

import math
import os

import numpy as np
import pytest

from visual_servo_core import vs_common as V


URDF = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "sim", "potato_arm_description",
    "urdf", "potato_arm.urdf.xacro"))


def test_urdf_is_findable():
    """A silent 'could not read' would make every other check here vacuous."""
    assert os.path.isfile(URDF), (
        "potato_arm.urdf.xacro not found at %s. Every assertion in this file "
        "parses that file, so a wrong path turns the whole module green "
        "without checking anything." % URDF)


def test_urdf_and_hand_eye_agree():
    """The whole point: two descriptions of one bracket, forced to match."""
    bad = V.check_camera_matches_urdf(URDF)
    assert not bad, (
        "potato_arm.urdf.xacro and hand_eye.yaml disagree about the camera "
        "mount:\n  " + "\n  ".join(bad))


def test_optical_axis_lies_on_the_tool_axis():
    """CAM_PITCH is not a free trim; -PI/2 is what puts the lens on the tool.

    camera_link +x is the viewing direction. Ry(CAM_PITCH) must carry it onto
    parent_link +z, which IS the tool axis, or the jaw leaves the picture.
    The 1e-12 tolerance is deliberate and is why hand_eye.yaml carries full
    double precision rather than a 7-dp rounding: at -1.5707963 the pointing
    error is 2.7e-8 rad, which this catches.
    """
    c, s = math.cos(V.CAM_PITCH), math.sin(V.CAM_PITCH)
    viewing_dir = np.array([c, 0.0, -s])          # Ry(theta) applied to +x
    assert np.allclose(viewing_dir, [0.0, 0.0, 1.0], atol=1e-12), (
        "CAM_PITCH %.17g maps camera +x to %s, not the tool axis [0,0,1]"
        % (V.CAM_PITCH, viewing_dir))


def test_eyes_are_inside_the_housing():
    """The failure D-28 would have caused if nobody looked.

    gemini305.yaml's baseline_m and housing width_m lie along the SAME axis.
    A baseline wider than the housing puts camera_left_optical_frame - the
    frame the renderer stamps every image with - in free air outside the shell.
    Nothing in the stack reports that: the images keep arriving, correctly
    stamped, from the wrong place.
    """
    half_span = V.CAM_BOX[1] / 2.0
    assert V.CAM_EYE_Y <= half_span + 1e-12, (
        "the left eye sits %.4f m off centre but the housing's half-span is "
        "only %.4f m, so the lens is %.1f mm OUTSIDE the camera"
        % (V.CAM_EYE_Y, half_span, 1000.0 * (V.CAM_EYE_Y - half_span)))


def test_housing_clears_the_wrist_body():
    """The 10 mm the bracket fills, kept through every housing change.

    rpy (0, -PI/2, 0) maps camera +z onto wrist -x, so the housing HEIGHT is
    the CLEARANCE axis. wrist_rot_link's collision box is 0.06 wide in x about
    the tool axis, so its upper face is at x = -0.030. The MEASURED clearance
    is 10 mm and the 10 mm bracket fills it exactly, so a taller housing (the
    Gemini 305 is 42 mm against the 30 mm it replaced) moves CAM_OFF_X, never
    the clearance. D-55.
    """
    wrist_upper_face_x = -0.030
    housing_lower_face_x = V.CAM_OFF[0] + V.CAM_BOX[2] / 2.0
    clearance = wrist_upper_face_x - housing_lower_face_x
    assert clearance >= 0.0, (
        "the camera housing intersects the wrist body: housing spans x "
        "%.4f..%.4f, wrist upper face is %.4f"
        % (V.CAM_OFF[0] - V.CAM_BOX[2] / 2.0, housing_lower_face_x,
           wrist_upper_face_x))
    assert abs(clearance - 0.010) < 1e-9, (
        "clearance is %.4f m, not the MEASURED 0.010 m the bracket fills. A "
        "housing-height change must move hand_eye.yaml translation x by half "
        "the change, not eat the clearance." % clearance)


def test_collision_offset_tracks_the_housing_depth():
    """camera_link's origin is the FRONT FACE, so the centroid is half a depth back.

    This was once a hardcoded -0.016 and would have stayed there when the
    depth changed, putting the collision box behind the geometry it models.
    """
    assert np.allclose(V.CAM_COL_OFF, [-V.CAM_BOX[0] / 2.0, 0.0, 0.0]), (
        "CAM_COL_OFF %s does not sit half a housing depth (%.4f) behind the "
        "front face" % (list(V.CAM_COL_OFF), V.CAM_BOX[0]))


@pytest.mark.parametrize("name", ["CAM_BOX_X", "CAM_BOX_Y", "CAM_BOX_Z",
                                  "CAM_MASS", "MOUNT_BOX_X", "MOUNT_BOX_Y",
                                  "MOUNT_BOX_Z", "MOUNT_MASS", "MOUNT_OFF_X"])
def test_geometry_is_a_named_property_not_a_literal(name):
    """the development notes' config convention, applied to the bracket.

    Every dimension the bracket and housing are built from has to be a named
    xacro property, so that the inertia expressions below them recompute
    instead of going stale. A literal here is how a halved link keeps an
    unhalved inertia tensor.
    """
    text = open(URDF).read()
    assert '<xacro:property name="%s"' % name in text, (
        "%s is not a named xacro property in potato_arm.urdf.xacro; the "
        "inertia expressions are derived from these and a literal breaks that"
        % name)


def test_camera_is_the_gemini305_spec_not_a_copy():
    """The housing and the stereo frames are DERIVED from gemini305.yaml.

    Two literal copies of a vendor spec (URDF and a runtime YAML) with a test
    comparing them is how D-28's halving had to be done by hand in three files.
    Since D-55 the URDF reads the spec through gemini305.xacro and vs_common
    reads the same file, so the check is that no copy exists at all.
    """
    spec = V.load_camera_spec()
    assert np.allclose(V.CAM_BOX, [spec["housing"]["depth_m"],
                                   spec["housing"]["width_m"],
                                   spec["housing"]["height_m"]], atol=1e-12)
    assert abs(V.CAM_EYE_Y - spec["baseline_m"] / 2.0) < 1e-12
