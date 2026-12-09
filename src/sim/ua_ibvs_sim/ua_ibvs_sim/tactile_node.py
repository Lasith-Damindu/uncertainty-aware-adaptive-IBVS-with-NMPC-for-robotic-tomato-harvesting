#!/usr/bin/env python3
"""Per-pad normal force, wrist wrench and slip, from the simulated gripper.

Implements MATH_SPEC Part 13. Read `docs/MATH_SPEC.md` before changing
anything here: that document is normative and this node is the implementation
of Eq. (53), (54) and (56).

WHAT THIS PUBLISHES, and at what rate
-------------------------------------
  ~/pad_force        std_msgs/Float64MultiArray  [F_left, F_right] newtons
  ~/wrist_wrench     geometry_msgs/WrenchStamped resultant at the load cell
  ~/slip             std_msgs/Float64MultiArray  [s_left, s_right] metres,
                                                 cumulative within a grasp
All three are published at `publish_rate_hz` (default 50), which is a
DOWNSAMPLE of the sensors' own 200 Hz, not a resample: each message carries the
latest sample, and the cumulative slip in Eq. (56) is integrated at the full
rate the pose stream delivers, not at the publish rate. Integrating at the
publish rate would lose path length between publishes, and slip is a path
integral.

use_sim_time is TRUE. Every rate and duration in this workspace is measured in
sim time; a wall-clock rate here would report the machine (the development notes).

WHY THE FRUIT POSE COMES FROM /sim/link_poses AND NOT FROM TF
--------------------------------------------------------------
robot_state_publisher owns /tf from `world` down through the arm. The fruit are
independent spawned models and are NOT in that tree; the simulator's own pose
stream carries them, which is exactly why config/gz_bridge.yaml bridges
dynamic_pose/info and pose/info onto topics of their own. See that file's note
on why they are deliberately not on /tf.

EVERY REJECT PRINTS THE MEASURED VALUE AND THE THRESHOLD, per the development notes.
"""
import math

import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage

try:
    from ros_gz_interfaces.msg import Contacts
    HAVE_CONTACTS = True
except ImportError:                                      # pragma: no cover
    HAVE_CONTACTS = False

SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, depth=10)

PADS = ("left", "right")

#: The prismatic finger joints, in the same order as PADS. Eq. (53'') reads
#: their actuator effort; _on_joint_states records why not a force sensor.
JOINT_LEFT = "gripper"
JOINT_RIGHT = "gripper_mimic"


class _Pad(object):
    """One tactile pad: its live contacts, its force and its slip integral."""

    def __init__(self, name):
        self.name = name
        self.force_n = 0.0            # Eq. (53)
        self.normal = np.array([0.0, 1.0, 0.0])
        self.n_points = 0
        self.slip_m = 0.0             # Eq. (56), cumulative
        self.peak_n = 0.0
        self.sum_n = 0.0
        self.samples = 0
        self.contact_time_s = 0.0
        self._prev_rel = None
        self._prev_t = None

    def reset(self):
        """New grasp attempt. Slip is per-attempt, not per-episode."""
        self.slip_m = 0.0
        self.peak_n = 0.0
        self.sum_n = 0.0
        self.samples = 0
        self.contact_time_s = 0.0
        self._prev_rel = None
        self._prev_t = None


class TactileNode(Node):
    def __init__(self):
        super().__init__("tactile_node")
        # use_sim_time is NOT declared here: rclpy declares it on every node
        # automatically, and re-declaring raises ParameterAlreadyDeclared.
        # MEASURED -- it killed this node on its first launch. The launch file
        # sets it to true, which is what matters: every rate and duration in
        # this workspace is measured in sim time.
        self.declare_parameter("world", "ibvs_bench")
        self.declare_parameter("model", "robovam_sim")
        self.declare_parameter("publish_rate_hz", 50.0)
        # MATH_SPEC (56): slip accumulates only while the pad is LOADED.
        # source: TODO-CITE. An order of magnitude below the lightest fruit's
        # weight (10.8 mm radius -> ~0.013 kg -> 0.13 N), so a carried fruit is
        # always above it.
        self.declare_parameter("f_min_n", 0.05)
        self.declare_parameter("fruit_frame_prefix", "fruit_")
        self.declare_parameter("pad_frames",
                               ["left_finger_link", "right_finger_link"])

        self.world = self.get_parameter("world").value
        self.model = self.get_parameter("model").value
        self.f_min = float(self.get_parameter("f_min_n").value)
        self.rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.pad_frames = list(self.get_parameter("pad_frames").value)
        self.fruit_prefix = self.get_parameter("fruit_frame_prefix").value

        self.pads = {p: _Pad(p) for p in PADS}
        self._pad_xyz = {p: None for p in PADS}
        self._fruit_xyz = {}
        self._tracked_fruit = None
        self.wrench = None
        self.pad_transverse = {p: 0.0 for p in PADS}

        if not HAVE_CONTACTS:
            self.get_logger().error(
                "ros_gz_interfaces is not importable, so contact messages "
                "cannot be typed. PAD FORCE AND SLIP ARE DISABLED; do not "
                "report a grasp-force result from this run.")

        self.pub_force = self.create_publisher(
            Float64MultiArray, "~/pad_force", 10)
        self.pub_slip = self.create_publisher(
            Float64MultiArray, "~/slip", 10)
        self.pub_wrench = self.create_publisher(
            WrenchStamped, "~/wrist_wrench", 10)

        if HAVE_CONTACTS:
            for p, frame in zip(PADS, self.pad_frames):
                self.create_subscription(
                    Contacts, "/gripper/%s/contacts" % p,
                    (lambda m, k=p: self._on_contacts(k, m)), SENSOR_QOS)
        # F_p COMES FROM THE PER-FINGER LOAD CELLS, NOT THE CONTACT PADS.
        # MATH_SPEC (53') and D-39: Fortress 6's contact sensor publishes
        # collision1/collision2/positions and nothing else, so the wrench sum
        # the original (53) needed was structurally zero -- in all 24 stored
        # runs, and in a controlled test with a static box clamped in the jaws
        # at 11.1 N on the wrist. The contact subscriptions above are kept
        # because WHICH bodies touched and WHERE is real data and (56) needs it
        # for the contact frame; they simply carry no force.
        # F_p COMES FROM THE FINGER JOINT'S ACTUATOR EFFORT.
        #
        # It came, briefly, from a force_torque sensor on each finger joint,
        # and that was WRONG BY A FACTOR OF 223. MEASURED with a static box
        # clamped in the jaws: the load cell read 0.0457 N while the joint
        # itself reported 10.20 N. A force_torque sensor reports the joint's
        # CONSTRAINT wrench, the reaction in the five directions the joint
        # blocks, and not the actuator force along the one direction it is free
        # to move. The finger joints are prismatic about y, so the grip force is
        # the actuator force along y and never appears in that wrench at all.
        # Taking |f_z| of it sampled a transverse reaction unrelated to
        # squeezing.
        #
        # The effort state interface IS the actuator force, is already declared
        # on both finger joints, and needs no new sensor.
        self.create_subscription(JointState, "/joint_states",
                                 self._on_joint_states, 10)
        self.create_subscription(WrenchStamped, "/gripper/wrist_wrench",
                                 self._on_wrench, SENSOR_QOS)
        for t in ("/sim/link_poses", "/sim/link_poses_all"):
            self.create_subscription(TFMessage, t, self._on_poses, 50)

        self.create_timer(1.0 / self.rate_hz, self._tick)
        self.get_logger().info(
            "tactile_node up: pads=%s f_min=%.3f N publish=%.0f Hz "
            "(MATH_SPEC Part 13)"
            % (",".join(self.pad_frames), self.f_min, self.rate_hz))

    # ------------------------------------------------------------- inputs
    def _on_wrench(self, msg):
        self.wrench = msg

    def _on_joint_states(self, msg):
        """Eq. (53''): F_p = |effort| of finger joint p.

        The finger joints are PRISMATIC, so their actuator effort is a force in
        newtons along the closing axis, which is exactly the normal force the
        pad presses with. `gripper` drives the left pad, `gripper_mimic` the
        right; both are commanded together and carry the same load.

        STILL A SCALAR, NOT A PRESSURE FIELD. A real DM-Tac returns a spatial
        array of normal force plus shear. No tactile-image claim from this.
        """
        for i, n in enumerate(msg.name):
            if i >= len(msg.effort):
                continue
            if n == JOINT_LEFT:
                self.pads[PADS[0]].force_n = abs(float(msg.effort[i]))
            elif n == JOINT_RIGHT:
                self.pads[PADS[1]].force_n = abs(float(msg.effort[i]))

    def _on_pad_load(self, pad_key, msg):
        """TRANSVERSE load on the finger joint. NOT the grip force.

        Kept because side-loading a finger during a grasp is real and this is
        the only thing that reports it. Published separately so it can never be
        mistaken for F_p.

        Superseded as the source of (53'): see _on_joint_states.

        The finger joints are PRISMATIC, so the axial component of the wrench
        they carry is exactly the normal force the pad presses with. Magnitude,
        because sign only encodes which way the joint is loaded and the two
        fingers oppose each other.

        THIS IS A SCALAR, NOT A PRESSURE FIELD. A real DM-Tac returns a spatial
        array of normal force plus shear; this does not, and no tactile-image
        claim may be made from it. See the correspondence note in
        potato_arm_gazebo.xacro and D-08.
        """
        f = msg.wrench.force
        self.pad_transverse[pad_key] = abs(float(f.z))

    def _on_contacts(self, pad_key, msg):
        """Eq. (53): F_p = sum_i (f_i . n_i) over the pad's contact points."""
        pad = self.pads[pad_key]
        total = 0.0
        nsum = np.zeros(3)
        npts = 0
        for c in msg.contacts:
            # ros_gz_interfaces/Contact carries parallel arrays; a contact with
            # no wrench entry contributes nothing rather than raising, because
            # a partially-filled message is a transport artefact, not a
            # physical event.
            for k, w in enumerate(getattr(c, "wrenches", []) or []):
                f = np.array([w.body1_wrench.force.x,
                              w.body1_wrench.force.y,
                              w.body1_wrench.force.z])
                nrm = np.array([0.0, 0.0, 0.0])
                if k < len(getattr(c, "normals", []) or []):
                    n = c.normals[k]
                    nrm = np.array([n.x, n.y, n.z])
                ln = float(np.linalg.norm(nrm))
                if ln > 1e-9:
                    nrm = nrm / ln
                    total += abs(float(np.dot(f, nrm)))
                    nsum += nrm
                else:
                    total += float(np.linalg.norm(f))
                npts += 1
        # DO NOT WRITE pad.force_n HERE. It is owned by _on_pad_load now;
        # `total` is always 0.0 on this stack because `wrenches` is empty, and
        # assigning it would clobber the real load-cell reading with a zero on
        # every contact message. That is precisely how F_p stayed at zero.
        pad.n_points = npts
        ln = float(np.linalg.norm(nsum))
        if ln > 1e-9:
            pad.normal = nsum / ln

    def _on_poses(self, msg):
        """Cache pad and fruit world positions from the simulator's stream."""
        for tr in msg.transforms:
            leaf = tr.child_frame_id.split("/")[-1]
            t = tr.transform.translation
            xyz = np.array([t.x, t.y, t.z])
            if leaf in self.pad_frames:
                self._pad_xyz[PADS[self.pad_frames.index(leaf)]] = xyz
            elif leaf.startswith(self.fruit_prefix) or "fruit" in leaf:
                self._fruit_xyz[leaf] = xyz
        self._accumulate_slip()

    # --------------------------------------------------------------- slip
    def _nearest_fruit(self):
        """The fruit the pads are actually on, by proximity to the jaw.

        NEAREST, not "the target": the sequencer's target is what it MEANT to
        grasp, and slip is a measurement of what actually touched the pad. On a
        knock those differ, and using the intended target would report slip for
        a fruit the gripper never contacted.
        """
        pts = [v for v in self._pad_xyz.values() if v is not None]
        if not pts or not self._fruit_xyz:
            return None, None
        jaw = np.mean(pts, axis=0)
        best, bd = None, None
        for name, xyz in self._fruit_xyz.items():
            d = float(np.linalg.norm(xyz - jaw))
            if bd is None or d < bd:
                best, bd = name, d
        return best, bd

    def _accumulate_slip(self):
        """Eq. (55)-(56). Integrated at the POSE rate, not the publish rate."""
        name, _ = self._nearest_fruit()
        if name is None:
            return
        if name != self._tracked_fruit:
            # A different fruit is now nearest: this is a new contact episode,
            # and carrying the previous fruit's relative displacement across
            # would book the swap itself as one enormous slip step.
            self._tracked_fruit = name
            for pad in self.pads.values():
                pad._prev_rel = None
                pad._prev_t = None
        t = self.get_clock().now().nanoseconds * 1e-9
        x_f = self._fruit_xyz[name]
        for key, pad in self.pads.items():
            x_p = self._pad_xyz[key]
            if x_p is None:
                continue
            rel = x_f - x_p
            if pad._prev_rel is not None and pad._prev_t is not None:
                dt = t - pad._prev_t
                if dt > 0.0:
                    if pad.force_n > self.f_min:
                        d = rel - pad._prev_rel
                        # tangential component only: the normal part is
                        # indentation of the fruit, which is compliance.
                        tang = d - float(np.dot(d, pad.normal)) * pad.normal
                        pad.slip_m += float(np.linalg.norm(tang))
                        pad.contact_time_s += dt
                        pad.peak_n = max(pad.peak_n, pad.force_n)
                        pad.sum_n += pad.force_n
                        pad.samples += 1
            pad._prev_rel = rel
            pad._prev_t = t

    # ---------------------------------------------------------------- out
    def _tick(self):
        f = Float64MultiArray()
        f.data = [self.pads["left"].force_n, self.pads["right"].force_n]
        self.pub_force.publish(f)
        s = Float64MultiArray()
        s.data = [self.pads["left"].slip_m, self.pads["right"].slip_m]
        self.pub_slip.publish(s)
        if self.wrench is not None:
            self.pub_wrench.publish(self.wrench)

    def summary(self):
        """Per-pad grasp statistics, for pipeline_recorder."""
        out = {}
        for key, pad in self.pads.items():
            out[key] = dict(
                peak_n=pad.peak_n,
                mean_n=(pad.sum_n / pad.samples) if pad.samples else None,
                slip_m=pad.slip_m,
                contact_time_s=pad.contact_time_s,
                samples=pad.samples)
        return out


def main(args=None):
    RT.init(args)
    node = TactileNode()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
