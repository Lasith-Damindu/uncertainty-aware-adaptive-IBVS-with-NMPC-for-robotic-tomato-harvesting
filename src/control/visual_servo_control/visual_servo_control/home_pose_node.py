#!/usr/bin/env python3
"""Drive the arm to its home pose once the controllers take over, then stop.

WHY THIS EXISTS. `ros_gz_sim create` sets the joint positions the description
declares, but that says nothing about what the CONTROLLERS will ask for. A
freshly spawned controller starts with its command buffer at zero, so the
instant the spawner activates it the arm is commanded to zero and leaves the
spawn pose -- measured under Classic: within ~20 s of launch the arm sat at
base_y -1.86 / shoulder_y 2.52 / elbow_y 1.15 instead of the commanded
-2.0995 / 2.7322 / 1.3708, the gripper had squeezed shut from 0.030 to 0.000,
and wrist_rot was spinning at 69 rad/s with its effort saturated on the way
down.

That silently defeats the home pose the launch file went to some trouble to
pick: the whole point of it is that fruit are in frame at a workable depth with
the camera bar clear of the mounting plane. Servoing from the collapsed pose
instead starts with an empty image.

============================================================================
THE ONE-SHOT LATCHED PUBLISH DID NOT SURVIVE THE PORT, AND IT COULD NOT
============================================================================
The ROS 1 node published home ONCE, latched, and then never again:

    "Published ONCE and latched, not on a timer: after this the servo laws own
     /arm_controller/command, and a node that kept re-asserting home would
     fight them every tick."

That is correct for a POSITION controller, where a held setpoint IS a held
pose. The benchmark loads `velocity_controllers/JointGroupVelocityController`
(controllers_potato_arm.yaml), where a held command is a held VELOCITY -- so
publishing the home vector once and latching it would command the arm to move
at 2.73 rad/s on shoulder_y, forever. Same message type, same shape, opposite
meaning. See ROS2_PORT.md M-23 for the general form of this trap.

So under a velocity interface this node CLOSES THE LOOP: it drives the joint
error to zero with a bounded proportional law, and when the arm has arrived it
commands EXACTLY ZERO and stops publishing. The end state is the same -- the
arm at home, this node silent, the servo laws free to take over -- but it is
reached rather than asserted. Under a position interface it behaves exactly as
the ROS 1 node did, one publish and done, because there that is right.

`arrived` is checked against the MEASURED joint state, so a home pose that was
commanded but never reached is reported rather than assumed.
"""
import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
from controller_manager_msgs.srv import ListControllers
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray

from visual_servo_control import command_out
from visual_servo_core import vs_common as V
from visual_servo_core import joint_spec  # noqa: E402

# THE PRE-D-62 BASELINE, and now only a FALLBACK. It is sim_params.yaml's
# target.arms.potato_arm.nominal_q, and it is correct only at the base_z that
# pose was derived for -- that file's own comment says so, and the greenhouse
# scene's base_z is DERIVED and no longer that value. On scene=bio /
# greenhouse_harvest the launch resolves the start pose with
# scene_geometry.approach_q and passes it as `home`, so the arm is driven to
# the same vector it was spawned at; this constant is what a node started with
# no `home` parameter gets, which is every other scene and any bare
# `ros2 run`. Do NOT re-sync it by hand to whatever the derivation returns --
# that would reintroduce the transcription the derivation exists to remove.
DEFAULT_HOME = [0.0, -2.0995, 2.7322, 1.3708, 0.0]
# The jaw fully open, per finger: the sequencer's OPEN (GRIPPER_MAX_OPEN / 2 in
# potato_arm.urdf.xacro). It was a transcribed 0.030, the pre-2026-09-08 jaw,
# and the arm went into every advance 54 mm open against a 56 mm fruit (D-73).
from visual_servo_control.grasp_sequencer_node import OPEN as DEFAULT_GRIP  # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class HomePose(Node):

    def __init__(self):
        super().__init__("home_pose")
        d = self.declare_parameter
        d("home", DEFAULT_HOME)
        d("gripper", DEFAULT_GRIP)
        d("timeout_s", 60.0)
        # D-83: True when the launch starts this node only after the
        # controllers were verified active (pick_place's after_controllers_ready)
        d("controllers_preverified", False)
        d("settle_s", 1.0)
        d("rate", 20.0)
        # Bounded proportional gain on joint error, rad/s per rad. 1.0 with the
        # rate ceiling below reaches a 2.7 rad move in about 7 s of sim time,
        # which is well inside the start delay the pipeline waits out anyway.
        d("gain", 1.0)
        d("max_rate", 0.4)          # rad/s, the arm's ceiling (vs_common)
        d("tol_rad", 0.01)
        d("command_topic", "/arm_velocity_controller/commands")
        d("command_interface", command_out.VELOCITY)
        d("gripper_topic", "/gripper_controller/commands")
        d("controllers", ["joint_state_broadcaster", "arm_velocity_controller",
                          "gripper_controller"])

        def p(n):
            return self.get_parameter(n).value

        self.home = np.asarray(p("home"), float)
        self.grip = float(p("gripper"))
        self.timeout_s = float(p("timeout_s"))
        self.controllers_preverified = bool(p("controllers_preverified"))
        self.settle_s = float(p("settle_s"))
        self.rate_hz = float(p("rate"))
        self.gain = float(p("gain"))
        self.max_rate = float(p("max_rate"))
        self.tol = float(p("tol_rad"))
        self.interface = p("command_interface")
        self.want = list(p("controllers"))

        self.pub_ready = self.create_publisher(Bool, "~/ready", LATCHED)
        self.pub_ready.publish(Bool(data=False))
        self.q = None
        self.cmd = command_out.CommandPublisher(
            self, p("command_topic"), self.interface)
        self.gripper = self.create_publisher(
            Float64MultiArray, p("gripper_topic"), LATCHED)
        # D-16 Option B phase 2: the arm's vocabulary, resolved once.
        self.joint_names = self._resolve_joints()

        self.create_subscription(JointState, "/joint_states", self._on_js, 1)
        self._listc = self.create_client(
            ListControllers, "/controller_manager/list_controllers")
        self._t0 = self.get_clock().now()
        self._active = False
        self._done = False
        self._arrived_at = None
        self.create_timer(1.0 / self.rate_hz, self._tick)


    def _resolve_joints(self):
        """This arm's joint names, from the controller that receives commands.

        D-16 Option B phase 2: the vocabulary is no longer a module constant.
        Falls back to vs_common.JOINT_ORDER and says so ONCE -- never per
        message -- so a node started without a controller_manager (hardware, or
        a bring-up race) still runs the potato_arm exactly as before instead of
        refusing to exist.
        """
        try:
            names, _limits = joint_spec.resolve(self)
            self.get_logger().info(
                "joints resolved from the controller: %s" % names)
            return names
        except Exception as exc:                                # noqa: BLE001
            self.get_logger().warning(
                "could not resolve this arm's joints (%s). Falling back to the "
                "potato_arm vocabulary %s. This is correct for arm:=potato_arm "
                "and WRONG for any other arm -- see DESIGN_DECISIONS D-16."
                % (exc, list(V.JOINT_ORDER)))
            return list(V.JOINT_ORDER)

    def _on_js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        why = V.joint_vocabulary_error(m.name, self.joint_names)
        if why:
            # Throttled, not silent. See vs_common.joint_vocabulary_error.
            self.get_logger().warn("home_pose: %s" % why,
                                   throttle_duration_sec=5.0)
            return
        self.q = np.array([m.position[idx[j]] for j in self.joint_names])

    def _elapsed(self):
        return (self.get_clock().now() - self._t0).nanoseconds * 1e-9

    def _controllers_ready(self):
        """True once every named controller reports `active`.

        `active`, NOT `running` -- ros2_control renamed the state and the ROS 1
        string matches nothing here, which presents as this node timing out
        against a perfectly healthy controller_manager (the development notes).

        Publishing before the controller is active is not merely early, it is
        LOST: the controller subscribes when it activates, so a message sent
        beforehand reaches nobody and the arm collapses anyway.
        """
        # D-83: the launch already gates this node on controller_startup's
        # CONTROLLERS_READY (verified active), so asking again only adds a
        # failure mode. MEASURED GUI run 7: the reply to the one list request
        # never arrived under the GUI's load, this node never left the wait,
        # and the sequencer's 90 s startup timeout ended the run.
        if self.controllers_preverified:
            return True
        if not self._listc.service_is_ready():
            return False
        # Keep the original future until its reply is consumed. Replacing it
        # each timer tick loses slow replies and queues unbounded RPCs while
        # controller_manager is busy completing an activation. But a reply
        # that never comes must not block forever: re-ask after 5 s (sim).
        pend = getattr(self, "_pending", None)
        if pend is not None and self._elapsed() - getattr(self, "_pending_t", 0.0) > 5.0:
            pend.cancel()
            self._pending = pend = None
        if pend is None:
            self._pending = self._listc.call_async(ListControllers.Request())
            self._pending_t = self._elapsed()
        prev = getattr(self, "_last_states", None)
        if prev is None:
            return False
        return all(n in prev for n in self.want)

    def _poll_states(self):
        fut = getattr(self, "_pending", None)
        if fut is not None and fut.done():
            self._pending = None
            self._last_states = set()
            try:
                res = fut.result()
            except Exception as exc:
                self.get_logger().warn("controller readiness request failed: %s" % exc,
                                       throttle_duration_sec=5.0)
                return
            if res is not None:
                self._last_states = {c.name for c in res.controller
                                     if c.state == "active"}

    def _tick(self):
        if self._done:
            return
        self._poll_states()

        if not self._active:
            if self._controllers_ready():
                # The controllers have just subscribed; give the connection a
                # moment or the first command races the subscriber
                # registration.
                if self._arrived_at is None:
                    self._arrived_at = self._elapsed()
                if self._elapsed() - self._arrived_at < self.settle_s:
                    return
                self._active = True
                self._arrived_at = None
                self.gripper.publish(
                    Float64MultiArray(data=[self.grip, self.grip]))
                self.get_logger().info(
                    "controllers active; driving to home %s, gripper %.3f "
                    "(open), interface=%s"
                    % (np.round(self.home, 4).tolist(), self.grip,
                       self.interface))
            elif self._elapsed() > self.timeout_s:
                self._done = True
                missing = sorted(set(self.want)
                                 - getattr(self, "_last_states", set()))
                self.get_logger().error(
                    "controllers did not reach `active` in %.0f s (sim). "
                    "Still not active: %s. The arm will sit at whatever the "
                    "zero command does to it."
                    % (self.timeout_s, ", ".join(missing) or "unknown"))
            return

        if self.q is None:
            return

        if self.interface == command_out.POSITION:
            # A held position setpoint IS a held pose: publish once, exactly as
            # the ROS 1 node did, and stop.
            self.cmd.publish(self.q, self.home, 1.0 / self.rate_hz)
            if np.max(np.abs(self.home-self.q)) < self.tol:
                self._done = True
                self.pub_ready.publish(Bool(data=True))
            elif self._elapsed() > self.timeout_s:
                self._done = True
                self.get_logger().error("home position arrival timed out; ready remains false")
            return

        err = self.home - self.q
        worst = float(np.max(np.abs(err)))
        if worst < self.tol:
            # ZERO, EXPLICITLY, and this is the line that matters. A velocity
            # controller holds its last command forever; simply falling silent
            # here would leave the arm creeping at the last commanded rate.
            self.cmd.publish(self.q, self.q, 1.0 / self.rate_hz)
            self._done = True
            self.pub_ready.publish(Bool(data=True))
            self.get_logger().info(
                "home reached: worst joint error %.4f rad < tol %.4f rad "
                "after %.1f s (sim). Commanding zero and standing down; the "
                "servo laws own the command topic from here."
                % (worst, self.tol, self._elapsed()))
            return

        if self._elapsed() > self.timeout_s:
            self.cmd.publish(self.q, self.q, 1.0 / self.rate_hz)
            self._done = True
            self.get_logger().error(
                "home NOT reached in %.0f s (sim): worst joint error %.4f rad "
                "> tol %.4f rad, at q=%s. Commanded zero anyway rather than "
                "leave the arm moving. The servo will start from the wrong "
                "pose." % (self.timeout_s, worst, self.tol,
                           np.round(self.q, 4).tolist()))
            return

        # Bounded proportional step, expressed as the NEXT position so
        # CommandPublisher does the units conversion in one place.
        dt = 1.0 / self.rate_hz
        step = np.clip(self.gain * err, -self.max_rate, self.max_rate) * dt
        self.cmd.publish(self.q, self.q + step, dt)


def main(args=None):
    RT.init(args)
    node = HomePose()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
