#!/usr/bin/env python3
"""POSITION-BASED visual servoing to a tomato.

WHAT MAKES THIS PBVS: the error lives in 3D. The detector's depth image is
deprojected into a fruit position in base_link, and the law drives the JAW to a
pre-grasp point short of it along the tool axis. Nothing in the error is a
pixel.

THE CONSTRAINT THIS LAW LIVES UNDER, and the reason both laws exist: stereo
depth has a floor and gaps, and a detection with no valid depth is unusable
here, where IBVS would carry on from the apparent radius alone. On the camera
D-55 replaced the floor (0.20 m) sat above the ~0.155 m camera-to-fruit
distance at grasp, so the 3D measurement vanished during EVERY approach. The
Gemini 305's floor is 0.04 m, so on this camera the measurement survives the
approach unless matching fails on the fruit - a smaller, measured asymmetry
(stereo_depth_audit), and the experiment's premise changes with it.

FOUR JOINTS + A HELD ROLL, on purpose. PBVS servos the JAW, and
arm_kin.jacob_jaw is 3x4 because wrist_rot rotates the jaw about its own axis
without translating it. The camera moving to the wrist changed what SEES the
fruit, not what MOVES it, so this law is unaffected and holds the roll at zero.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-22)
---------------------------------------------------
* The rospy.Rate loop became a timer at `rate`, with the once-per-new-frame
  gate kept intact - see ibvs_node for the failure that gate prevents.
* THE COMMAND INTERFACE IS EXPLICIT AND CHECKED -- see command_out and M-23.
* dynamic_reconfigure -> ROS 2 parameters via servo_tuner, preserving the gain
  buffering.
* `latch=True` -> TRANSIENT_LOCAL durability.
* Like ibvs_node, `command_interface` selects between the integrated position
  setpoint and the equivalent velocity.
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from rclpy.time import Time
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String

from potato_arm_kinematics import arm_kin as K
from potato_arm_msgs.msg import PotatoDetectionArray
from visual_servo_core import vs_common as V
from visual_servo_control import servo_input_guard as INPUT_GUARD
from visual_servo_core import joint_spec  # noqa: E402

from visual_servo_control.command_out import CommandPublisher
from visual_servo_control.servo_tuner import ServoTuner

LATCHED_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)

TUNED = ("lambda", "lambda_pitch", "damping", "max_joint_rate",
         "max_joint_step", "pos_tol_m", "pitch_tol_rad", "settle_ticks",
         "pregrasp_jaw_dist_m")


class PBVS(Node):
    def __init__(self):
        super().__init__("pbvs_node")

        self.declare_parameter("rate", 20.0)
        self.declare_parameter("start_enabled", False)
        self.declare_parameter("gripper_len_m", float(K.GRIPPER_LEN_DEFAULT))
        self.declare_parameter("command_topic", "/arm_controller/commands")
        self.declare_parameter("command_interface", "position")

        self.rate_hz = float(self.get_parameter("rate").value)
        self.enabled = bool(self.get_parameter("start_enabled").value)
        self.gripper_len = float(self.get_parameter("gripper_len_m").value)

        # Driven by the tuner from the shared parameter table.
        self.lam = self.lam_pitch = self.damping = None
        self.max_rate = self.max_step = None
        self.pos_tol = self.pitch_tol = self.settle_ticks = None
        # Jaw-referenced pre-grasp gap; see the note in ibvs_node. Replaces the
        # old (pregrasp_cam_dist_m - cam_to_jaw_m) pair with the same value,
        # pose-independent and shared with the sequencer's advance.
        self.pregrasp_jaw = None
        self.tune = {}

        self.q = None
        self.det = None
        self.track_xyz = None
        self.ok_count = 0
        self.last_ctrl_stamp = None
        self.converged = False
        self.depth_lost_since = None

        # NO extra_zeros. PBVS drives four joints and holds the roll, and
        # CommandPublisher now reconciles that by HOLDING q's trailing entries
        # before it converts units. Appending a zero here instead crashed the
        # velocity path outright and, on the position path, commanded the roll
        # to 0 rather than holding it -- see command_out.publish.
        self.cmd = CommandPublisher(
            self, self.get_parameter("command_topic").value,
            self.get_parameter("command_interface").value)
        self.pub_conv = self.create_publisher(Bool, "~/converged", LATCHED_QOS)
        self.pub_state = self.create_publisher(String, "~/state", 1)
        INPUT_GUARD.install(self)

        # LIVE GAIN TUNING, seeded with THIS law's own defaults so bringing a
        # second law up does not snap this one onto one gain. Gains are
        # buffered until the servo is idle - see servo_tuner.
        self.tuner = ServoTuner(self, TUNED,
                                defaults={"lambda": 0.8, "damping": 0.02})
        if self.max_rate is None:
            self.max_rate = self.max_step * self.rate_hz

        self.create_subscription(PotatoDetectionArray, "~/detections",
                                 self._on_det, 1)
        # D-16 Option B phase 2: the arm's vocabulary, resolved once.
        self.joint_names = self._resolve_joints()

        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.create_subscription(Bool, "~/enable", self._on_enable, 1)

        ok, detail = self.cmd.verify_against_controller_manager()
        if not ok:
            self.get_logger().fatal("pbvs: " + detail)
            raise SystemExit(2)
        self.get_logger().info("pbvs: command check: " + detail)

        self.create_timer(1.0 / max(self.rate_hz, 1.0), self._tick)
        self.get_logger().info(
            "pbvs_node up: lambda=%.2f lambda_pitch=%.2f damping=%.3f "
            "interface=%s on %s enabled=%s"
            % (self.lam, self.lam_pitch, self.damping, self.cmd.interface,
               self.cmd.topic, self.enabled))

    # ---------------------------------------------------------- callbacks
    def _on_enable(self, m):
        self.enabled = bool(m.data)
        if not self.enabled:
            self.ok_count = 0
            self.converged = False
            self.track_xyz = None
        INPUT_GUARD.acknowledge(self)
        self.get_logger().info(
            "pbvs: %s" % ("ENABLED" if self.enabled else "disabled"))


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
            self.get_logger().warn("pbvs: %s" % why, throttle_duration_sec=5.0)
            return
        self.q = np.array([m.position[idx[j]] for j in self.joint_names])
        self.input_joint_stamp = m.header.stamp.sec + m.header.stamp.nanosec*1e-9

    def _on_det(self, m):
        self.det = m
        if self.enabled and not m.detections:
            INPUT_GUARD.stop(self)

    def _say(self, text):
        self.pub_state.publish(String(data=text))

    # -------------------------------------------------------------- target
    def _pick(self):
        """Nearest valid 3D detection to the one being tracked.

        Only detections with table_frame_valid can be used: without depth
        there is no 3D point, which is the whole constraint this node lives
        under."""
        if self.det is None:
            return None
        ds = [d for d in self.det.detections if d.table_frame_valid]
        if not ds:
            return None
        if self.track_xyz is None:
            # Commit to the fruit nearest the current jaw, not the nearest to
            # the base - the arm should grab what it is already reaching for.
            jaw = K.jaw_position(self.q, self.gripper_len)
            best = min(ds, key=lambda d: (d.table_x_m - jaw[0]) ** 2 +
                                         (d.table_y_m - jaw[1]) ** 2 +
                                         (d.table_z_m - jaw[2]) ** 2)
        else:
            t = self.track_xyz
            best = min(ds, key=lambda d: (d.table_x_m - t[0]) ** 2 +
                                         (d.table_y_m - t[1]) ** 2 +
                                         (d.table_z_m - t[2]) ** 2)
        self.track_xyz = np.array([best.table_x_m, best.table_y_m,
                                   best.table_z_m])
        return best

    # ---------------------------------------------------------------- loop
    def _tick(self):
        self.tuner.apply_if_safe(idle=not self.enabled)
        if self.q is None or not self.enabled:
            return

        if not INPUT_GUARD.fresh(self):
            return

        # Act once per NEW frame, not once per tick: this timer runs at
        # rate_hz against a 4-6 Hz camera, and reusing a measurement for three
        # or four commands makes the loop integrate its own stale data and
        # overshoot. See ibvs_node's gate for the measurement.
        stamp = self.det.header.stamp if self.det is not None else None
        if stamp is None or stamp == self.last_ctrl_stamp:
            return
        dt = (0.0 if self.last_ctrl_stamp is None
              else (Time.from_msg(stamp)
                    - Time.from_msg(self.last_ctrl_stamp)).nanoseconds * 1e-9)
        dt = min(max(dt, 1.0 / 60.0), 0.5)
        self.last_ctrl_stamp = stamp

        d = (next((d for d in self.det.detections if d.table_frame_valid), None)
             if self.managed_target else self._pick())
        if d is None:
            INPUT_GUARD.stop(self)
            # Distinguish "no fruit" from "fruit but no depth": the second is
            # the interesting one and must not be reported as the first.
            any_det = self.det is not None and len(self.det.detections) > 0
            now = self.get_clock().now()
            if self.depth_lost_since is None:
                self.depth_lost_since = now
            held = (now - self.depth_lost_since).nanoseconds * 1e-9
            self._say("depth_lost (fruit visible, no valid depth) for %.1fs"
                      % held if any_det else "no detection")
            self.ok_count = 0
            return
        self.depth_lost_since = None

        p_fruit = np.array([d.table_x_m, d.table_y_m, d.table_z_m])

        # Desired jaw position: short of the fruit along the CURRENT approach
        # direction, by however much the camera standoff implies. Backing off
        # along the tool axis (rather than toward the base) keeps the fruit on
        # the optical axis while the arm closes in.
        approach = K.tool_axis(self.q)
        p_des = p_fruit - self.pregrasp_jaw * approach

        jaw = K.jaw_position(self.q, self.gripper_len)
        e_pos = p_des - jaw

        # Tool pitch: aim for the achievable pitch closest to straight at the
        # fruit, taken from arm_kin's own IK rather than invented here.
        q_ik, info = K.ik_best_pitch(p_des, gripper_len=self.gripper_len,
                                     require_ticks=False)
        if q_ik is not None:
            pitch_des = np.radians(info["pitch_deg"])
        else:
            pitch_des = V.tool_pitch(self.q)
        e_pitch = np.arctan2(np.sin(pitch_des - V.tool_pitch(self.q)),
                             np.cos(pitch_des - V.tool_pitch(self.q)))

        # Stack the 4-D task: 3 rows of jaw position, 1 row of tool pitch.
        Jp = K.jacob_jaw(self.q, self.gripper_len)          # 3x4
        Jt = np.array([[0.0, 1.0, 1.0, 1.0]])               # d(Sigma)/dq
        Jtask = np.vstack([Jp, Jt])                         # 4x4
        err = np.concatenate([self.lam * e_pos, [self.lam_pitch * e_pitch]])

        dq = (V.damped_pinv(Jtask, self.damping) @ err) * dt
        q_new, ok, why = V.safe_step(self.q, dq, self.max_rate * dt)
        if not ok:
            self.get_logger().warn("pbvs: step refused (%s)" % why,
                                   throttle_duration_sec=2.0)

        # STILL FOUR + a held roll, on purpose - see the module header.
        self.cmd.publish(self.q, q_new, dt)

        done = (np.linalg.norm(e_pos) < self.pos_tol
                and abs(e_pitch) < self.pitch_tol)
        self.ok_count = self.ok_count + 1 if done else 0
        newly = self.ok_count >= self.settle_ticks
        if newly != self.converged:
            self.converged = newly
            self.pub_conv.publish(Bool(data=self.converged))
        self._say("|e_pos|=%.4fm e_pitch=%+.3frad fruit=(%.3f,%.3f,%.3f) %s"
                  % (np.linalg.norm(e_pos), e_pitch, p_fruit[0], p_fruit[1],
                     p_fruit[2], "CONVERGED" if self.converged else ""))


def main(args=None):
    RT.init(args)
    node = PBVS()
    # RT.spin, NOT rclpy.spin, AND THE COMMENT THAT USED TO BE HERE WAS WRONG.
    # It said ExternalShutdownException "is what rclpy raises when the process
    # is asked to stop from outside" and that catching it kept the log clean.
    # MEASURED, in a reproduction with no workspace code in it: catching
    # KeyboardInterrupt AND ExternalShutdownException still exits 1 on SIGINT,
    # 4 times out of 4, because rclpy's own signal handler tears the context
    # down while `spin` is mid-take and pybind11 raises a plain RuntimeError
    # before either of those exists to be caught. See
    # visual_servo_core.node_runtime for the measurement and the fix.
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
