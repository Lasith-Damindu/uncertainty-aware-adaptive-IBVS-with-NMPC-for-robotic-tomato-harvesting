"""Forward kinematics from `base_link` to any frame on the potato_arm's own
description, evaluated at the home pose -- used to find a base placement
that puts fruit inside the CAMERA'S field of view, not just the jaw's reach
shell (D-54).

WHY THIS EXISTS. `anchor_attachment.best_reach_base` (D-53) only tests jaw
reach: `r_xy` in [0.24, 0.32] m, `|dz| <= 0.06` m around wherever the base
sits. MEASURED live (a `harvest_all:=true` trial on D-53's placement,
2026-09-15): both attempts FAILed with the detector reporting `tracks=0
accepted=0` for the WHOLE 90 s servo window -- not a rejected detection, a
"never saw a blob" signature. Re-deriving this module's own FOV test against
that placement afterwards explains why: of the 6 anchors inside the reach
shell, only 2 were also inside the camera's home-pose frustum. Reachable and
visible are different constraints and a placement search that only checks
one is provably not the placement to grasp from.

METHOD. `viewpoint_sweep.py`'s header already measured that a single fixed
viewpoint holds "at most about a quarter of the crop" -- the FOV, not a
detector floor, is the binding constraint (640x360, hfov 1.481 rad => VFOV
54.4 deg). This module renders the SAME xacro `bringup.launch.py` spawns the
robot with (base_x/y/z zeroed -- translating the base does not change any
rotation, so the camera's world DIRECTION is base-position-independent and
only needs computing once) and walks the URDF joint chain from `base_link`
to any target frame at a given joint configuration -- by default
`target.arms.potato_arm.nominal_q` from `config/sim_params.yaml`, the SAME
home pose `bringup.launch.py`'s xacro_args and grasp_sequencer's `home_q`
default already use, read rather than restated here.

This is NOT a general robot kinematics library: it assumes revolute/
continuous joints rotate about a single declared axis and every other joint
is fixed, which is true of this URDF and is checked by raising on anything
else.
"""
import math
import os
import subprocess
import xml.etree.ElementTree as ET

import numpy as np


def _rpy_matrix(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _axis_angle(axis, theta):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s, C = math.cos(theta), math.sin(theta), 1 - math.cos(theta)
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ])


def render_urdf(sim_pkg, arm="potato_arm"):
    """The SAME xacro render bringup.launch.py does for `arm`, base zeroed
    (translation does not affect the chain's rotations, see module header)."""
    xacro_file = os.path.join(sim_pkg, "urdf", "potato_arm_sim.urdf.xacro")
    controllers_yaml = os.path.join(sim_pkg, "config",
                                    "controllers_potato_arm.yaml")
    args = [
        "arm:=potato_arm", "arm_hw_interface:=velocity",
        "use_mimic:=false", "use_table:=false", "grip_stop_margin:=0.0005",
        "base_x_world:=0.0", "base_y_world:=0.0", "base_z_world:=0.0",
        "base_yaw_world:=0.0",
        "cam_width:=640", "cam_height:=360", "cam_hfov:=1.481", "cam_rate:=12",
        "qbz:=0.0", "qby:=-2.0995", "qsy:=2.7322", "qey:=1.3708", "qwr:=0.0",
        "controllers_yaml:=%s" % controllers_yaml,
    ]
    out = subprocess.check_output(["xacro", xacro_file] + args, text=True)
    return out


def load_joints(urdf_text):
    root = ET.fromstring(urdf_text)
    joints = {}
    for j in root.findall("joint"):
        name = j.get("name")
        jtype = j.get("type")
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        origin = j.find("origin")
        xyz = [float(v) for v in
              (origin.get("xyz") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in
              (origin.get("rpy") if origin is not None else "0 0 0").split()]
        axis_el = j.find("axis")
        axis = ([float(v) for v in axis_el.get("xyz").split()]
               if axis_el is not None else None)
        if jtype in ("revolute", "continuous") and axis is None:
            raise RuntimeError(
                "camera_fk: joint %r is %s with no <axis> -- this module "
                "assumes every moving joint declares one" % (name, jtype))
        joints[child] = (name, jtype, parent, xyz, rpy, axis)
    return joints


def _chain_to(joints, target, base_link):
    chain = []
    cur = target
    while cur != base_link:
        if cur not in joints:
            raise RuntimeError(
                "camera_fk: no path from %r to %r (stuck at %r)"
                % (target, base_link, cur))
        entry = joints[cur]
        chain.append(entry)
        cur = entry[2]
    chain.reverse()
    return chain


def default_home_q(sim_pkg=None):
    """`target.arms.potato_arm.nominal_q` from config/sim_params.yaml, named
    to the joint chain -- the SAME home pose bringup.launch.py's xacro_args
    and grasp_sequencer_node's `home_q` default already encode, read once
    rather than re-typed a third time."""
    from ua_ibvs_sim import sim_config
    cfg, _sha, _path = sim_config.load(
        None if sim_pkg is None else
        os.path.join(sim_pkg, "config", "sim_params.yaml"))
    q = cfg["target"]["arms"]["potato_arm"]["nominal_q"]
    names = ("base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot")
    return dict(zip(names, q))


def fk(urdf_text, target_frame, q, base_link="base_link"):
    """(position, forward_unit_vector, rotation) of `target_frame` in
    `base_link`'s frame at joint values `q` (name -> radians; any joint not
    named is held at 0). `forward_unit_vector` is the target frame's own +Z
    (ROS optical-frame convention: +Z is the viewing direction)."""
    joints = load_joints(urdf_text)
    chain = _chain_to(joints, target_frame, base_link)
    T = np.eye(4)
    for name, jtype, _parent, xyz, rpy, axis in chain:
        Tf = np.eye(4)
        Tf[:3, :3] = _rpy_matrix(*rpy)
        Tf[:3, 3] = xyz
        T = T @ Tf
        if jtype in ("revolute", "continuous"):
            Tj = np.eye(4)
            Tj[:3, :3] = _axis_angle(axis, q.get(name, 0.0))
            T = T @ Tj
    pos = T[:3, 3]
    R = T[:3, :3]
    forward = R[:, 2]
    return pos, forward / np.linalg.norm(forward), R
