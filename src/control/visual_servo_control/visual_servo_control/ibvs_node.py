#!/usr/bin/env python3
"""IMAGE-BASED visual servoing to a tomato, eye-in-hand.

WHAT MAKES THIS IBVS: the error lives in the IMAGE. Nothing here ever
reconstructs the fruit's 3D position in the world. The three features are

    u, v   the blob centroid in pixels   -> where the fruit is in frame
    r      its apparent radius in pixels -> how far away it is

and the controller drives (u, v, r) to (cx, cy, r*), where (cx, cy) is the
principal point and r* is the radius the fruit subtends at the pre-grasp
standoff. Feature error goes to zero exactly when the fruit is centred at the
right range, which is the pre-grasp pose - so the goal is expressed purely in
image terms, never in metres.

DEPTH WITHOUT A DEPTH SENSOR. The interaction matrix needs a range Z. IBVS
takes it from the apparent radius of a sphere of known size, Z = fx*R/r, not
from the stereo camera. That is the decisive practical difference from
pbvs_node on this rig: stereo depth has a floor and gaps (the Gemini 305's
operating minimum is 0.04 m, and SGBM fails on untextured skin - D-55), so
PBVS can lose its measurement during the approach while IBVS keeps every
feature it needs for as long as the fruit is in the image. The price is an
assumption PBVS does not make - that the
fruit is the nominal size - and a fruit that is 20% off nominal yields a range
that is 20% off, which the experiment measures rather than hides.

FIVE JOINTS, THREE FEATURES. camera_link hangs off wrist_rot_link (the
5th servo's link) since 2026-08-15, so all five joints move the camera --
wrist_rot included, which was NOT true on the old elbow mount. The feature
Jacobian is therefore L*J with L 3x6 and J 6x5, giving 3x5 - three constraints
on five joints, TWO redundant DOF.

That redundancy is no longer left to the damped pseudo-inverse. wrist_rot is
the grasp-roll joint, and roll is not an image quantity - it is set by how the
gripper has to meet the fruit - so the law is task-priority:

    dq = J+ (lambda e)  +  (I - J+ J) dq_roll

with the roll driven through the null-space projector, where it cannot fight
the image task. See the block in __init__.

Publishes its own convergence state so a grasp sequencer can decide when the
pre-grasp is good enough to commit to the final open-loop advance.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-22)
---------------------------------------------------
* The rospy.Rate loop became a timer at `rate`. THE ONCE-PER-NEW-FRAME GATE IS
  KEPT EXACTLY: the law still acts only when the detection stamp CHANGES, which
  is the fix for the failure documented at that gate. A timer alone would
  reintroduce it.
* `CameraInfo.K` -> `.k`.
* THE COMMAND INTERFACE IS NOW EXPLICIT AND CHECKED. These laws were written
  against a POSITION controller and publish an integrated setpoint; the
  benchmark simulation loads a VELOCITY controller on a different topic.
  Handing the ROS 1 payload to it commands rad/s where radians were meant. See
  command_out and M-23; `command_interface` and `command_topic` are parameters,
  and a contradiction with the live controller_manager is refused at startup.
* dynamic_reconfigure -> ROS 2 parameters via servo_tuner, which preserves the
  gain BUFFERING semantics.
* `latch=True` -> TRANSIENT_LOCAL durability.

WHAT THIS NODE COMMANDS. `command_interface:=position` publishes the
integrated setpoint q_new, as under ROS 1. `command_interface:=velocity`
publishes (q_new - q)/dt instead -- the SAME clamped decision, re-encoded --
which is what the benchmark's velocity controller needs. The choice is checked
against the running controller_manager at startup and a contradiction is
refused, because the failure mode is the arm being commanded at ten times its
ceiling on the first frame. See command_out.
"""
import json
import math
import time
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from visual_servo_core import node_runtime as RT
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool, Float64MultiArray, String

from potato_arm_kinematics import arm_kin as K
from potato_arm_msgs.msg import PotatoDetectionArray
from visual_servo_core import blob_split as S      # only for its guarded cv2
from visual_servo_core import blob_track as T
from visual_servo_core import vs_common as V
from visual_servo_core.jacobian_estimator import JacobianEstimator, MODES as JEST_MODES
from visual_servo_control import servo_input_guard as INPUT_GUARD
from visual_servo_core import joint_spec  # noqa: E402

from visual_servo_control import image_guards
from visual_servo_control import params as P
from visual_servo_control import radius_hold as RH
from visual_servo_control import feedforward as FF
from visual_servo_control import gain_modes as GM
from visual_servo_control import servo_law
from visual_servo_control.command_out import CommandPublisher
from visual_servo_control.servo_tuner import ServoTuner

cv2 = S.cv2
HAVE_CV2 = S.HAVE_CV2

SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)
LATCHED_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)

# The parameters this law uses, from the shared table.
TUNED = ("lambda", "lambda_0", "lambda_inf", "lambda_dot_0", "lambda_adaptive",
         "damping", "max_joint_rate", "max_joint_step", "step_frac",
         "pixel_tol", "radius_tol_px", "settle_ticks", "fruit_radius_m",
         "radius_bias_px", "pregrasp_jaw_dist_m", "miss_tolerance",
         "k_v", "k_r", "d0", "kf_meas_px", "kf_meas_r_px", "kf_accel_px_s2",
         "feature_margin_px", "feature_backoff_gain", "camera_v_max_px_s", "image_guards",
         "singularity_recovery_enabled", "singularity_recovery_gain",
         "singularity_recovery_max_step", "target_stationary_px_s",
         "radius_hold", "radius_hold_min_frames", "radius_hold_min_aspect",
         "radius_predict",
         "feedforward", "feedforward_min_hits", "target_retention",
         "joint_limit_zone_rad")


class IBVS(Node):
    def __init__(self, node_name="ibvs_node"):
        # node_name is an argument ONLY so hybrid_node can subclass this law
        # without inheriting its name. It matters: the sequencer addresses the
        # law it is driving as /<method>_node/enable and /<method>_node/
        # converged, so a hybrid run whose node called itself ibvs_node would
        # publish its convergence where nothing was listening -- presenting as
        # "the servo never converged" against a law that had.
        super().__init__(node_name)

        # Structural parameters: not gains, not live-tunable.
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("start_enabled", False)
        self.declare_parameter("gripper_len_m", float(K.GRIPPER_LEN_DEFAULT))
        self.declare_parameter("grasp_roll_rad", 0.0)
        self.declare_parameter("roll_gain", 1.5)
        self.declare_parameter("roll_feedforward", True)
        self.declare_parameter("manipulability_min_sigma", 1.0)
        # SINGULARITY RECOVERY. When the feature Jacobian becomes ill-conditioned
        # (sigma_min < manipulability_min_sigma) AND the target is stationary,
        # instead of holding pose indefinitely, execute a small null-space motion
        # to improve conditioning. The recovery searches the null space of L@J
        # for a joint velocity that increases sigma_min, clamped to joint limits
        # and velocity bounds.
        self.declare_parameter("singularity_recovery_enabled", True)
        self.declare_parameter("singularity_recovery_gain", 0.5)
        self.declare_parameter("singularity_recovery_max_step", 0.02)
        self.declare_parameter("target_stationary_px_s", 2.0)
        self.declare_parameter("occlusion_latch_m", 0.12)
        # ONLINE JACOBIAN ESTIMATION (uncalibrated IBVS). The analytic
        # J = L(s, Z) @ J_cam(q) is corrected online from the measured error
        # change under the measured joint step: J_hat = J + D, D updated by a
        # Broyden secant step or by RLS. See visual_servo_core/
        # jacobian_estimator.py. Default `none` keeps the validated analytic
        # law; set broyden or rls to enable. Structural, not live-tunable:
        # switching the estimator mid-approach would change the law under a
        # moving arm.
        self.declare_parameter("jacobian_estimator", "none")
        self.declare_parameter("jacobian_alpha", 0.3)
        self.declare_parameter("jacobian_delta_min_rad", 1.0e-3)
        self.declare_parameter("jacobian_beta_reset", 0.5)
        self.declare_parameter("jacobian_innovation_max_px", 40.0)
        self.declare_parameter("jacobian_rls_gamma", 0.99)
        self.declare_parameter("jacobian_rls_p0", 1.0e3)
        self.declare_parameter("jacobian_rls_p_max", 1.0e4)
        self.declare_parameter("publish_debug_image", True)
        # WHERE THE OUTPUT GOES, AND IN WHAT UNITS. Explicit, and verified
        # against the running controller -- see command_out. Defaults are the
        # ROS 1 ones, which is a POSITION controller.
        self.declare_parameter("command_topic", "/arm_controller/commands")
        self.declare_parameter("command_interface", "position")

        self.rate_hz = float(self.get_parameter("rate").value)
        jest_mode = str(self.get_parameter("jacobian_estimator").value).strip().lower()
        if jest_mode not in JEST_MODES:
            # No silent fallback to the analytic law: a run that asked for an
            # estimator and quietly ran without one would be reported wrongly.
            self.get_logger().fatal(
                "ibvs: jacobian_estimator=%r is not one of %s" % (jest_mode, JEST_MODES))
            raise SystemExit(2)
        self.jest = JacobianEstimator(
            mode=jest_mode,
            alpha=float(self.get_parameter("jacobian_alpha").value),
            delta_min=float(self.get_parameter("jacobian_delta_min_rad").value),
            beta_reset=float(self.get_parameter("jacobian_beta_reset").value),
            innovation_max=float(self.get_parameter("jacobian_innovation_max_px").value),
            gamma=float(self.get_parameter("jacobian_rls_gamma").value),
            p0=float(self.get_parameter("jacobian_rls_p0").value),
            p_max=float(self.get_parameter("jacobian_rls_p_max").value))
        # (frame index, e, q, analytic Js, target id, range mode, ff) of the last
        # frame on which a command was actually sent. An update is taken only
        # between two CONSECUTIVE commanded frames, so a frame skipped for
        # "no detection", the occlusion latch or a singular hold never pairs
        # a measured step with the wrong error change.
        self._jest_prev = None
        self._ctrl_frame = 0
        self.enabled = bool(self.get_parameter("start_enabled").value)
        # The goal pixel is placed on the JAW axis rather than the lens axis -
        # see the derivation of p_star in _control(). The camera-to-jaw
        # geometry that needs is read from the kinematics per pose, via
        # vs_common.cam_to_jaw_dist(q), not from a parameter.
        self.gripper_len = float(self.get_parameter("gripper_len_m").value)

        # ============ FIVE JOINTS, AND WHAT THE FIFTH ONE IS FOR ============
        # The camera moved to wrist_rot_link on 2026-08-15, so q5 is now inside
        # the camera chain and L@J is 3x5: three image constraints against five
        # joints, a TWO-dimensional null space.
        #
        # q5 is also the grasp-roll joint, and roll is not an image quantity --
        # it is set by how the gripper has to meet the fruit. So the law is
        # task-priority, not a plain pseudo-inverse over five joints:
        #
        #   dq = J+ (lambda e)  +  (I - J+ J) dq_roll
        #
        # The primary task owns the image; the secondary drives q5 toward
        # ~grasp_roll_rad THROUGH THE NULL SPACE, so it can never fight the
        # image error. If the two conflict, the image wins and the roll simply
        # does not fully converge -- which is the correct precedence for a
        # pre-grasp.
        self.grasp_roll = float(self.get_parameter("grasp_roll_rad").value)
        self.roll_gain = float(self.get_parameter("roll_gain").value)
        # Feed-forward the image motion a roll will cause. On-axis it is
        # exactly zero (the tool axis IS the roll axis), and it grows with the
        # target's lateral error -- so this is a refinement that speeds
        # convergence, not a fix for an instability.
        self.roll_feedforward = bool(
            self.get_parameter("roll_feedforward").value)

        # SINGULARITY GATE. sigma_min of L@J, in px/rad: the gain of the
        # worst-conditioned task direction. Measured on this mount it runs
        # 6.6 (home) to 9.3 (elbow back), so 2.0 is a real margin rather than a
        # number that trips constantly. Yoshikawa's w is also computed but is
        # ~1e6 here because L carries pixel units, which makes it useless as a
        # fixed threshold.
        self.manip_min = float(
            self.get_parameter("manipulability_min_sigma").value)

        # OCCLUSION LATCH. Past this range the gripper fills the lower frame
        # and starts eating the fruit, so the last good estimate is frozen and
        # the rest of the approach is open loop. Distance is camera->fruit
        # along the optical axis, which is what the detector reports.
        self.latch_dist = float(self.get_parameter("occlusion_latch_m").value)
        self.latched = False
        self.latch_q = None

        self.K = None
        self.q = None
        self.det = None
        self.img = None               # latest RGB frame, for the debug overlay
        # Association is a Kalman tracker, not "nearest centroid". See
        # blob_track.py for why, and _pick for how the target is held.
        self.tracker = T.Tracker()
        self.target_id = None
        self.tune = {}

        # Attributes the tuner drives. Seeded here so they exist before the
        # tuner's startup apply; the values come from the parameter table.
        self.lam = self.lam_0 = self.lam_inf = self.lam_dot_0 = self.lam_adaptive = None
        self.damping = self.max_rate = self.max_step = None
        self.px_tol = self.r_tol = self.settle_ticks = None
        self.fruit_r = self.r_bias = self.pregrasp_jaw = None
        self.feature_margin_px = self.feature_backoff_gain = self.camera_v_max_px_s = None
        self.image_guards = True
        self.joint_limit_zone = 0.0        # D-68; set from params.py by the tuner
        # readiness T3.1 (H1): per-fruit radius for equation (3). OFF by
        # default; range_radius_m is what (3) used on the last frame.
        self.radius_hold = False
        self.radius_hold_min_frames = self.radius_hold_min_aspect = None
        self.rhold = None
        self.img_wh = None
        self.range_radius_m = None
        # D-85: radius prediction for a degraded blob. fruit_base is the
        # target's centre in base_link from its last clean frame.
        self.radius_predict = False
        # D-85: the hold's fruit, by position (base_link), and the joint pose
        # of the last idle sample (idle frames calibrate only while the arm is still)
        self._hold_xyz = None
        self._idle_stamp = None
        self._idle_q = None
        self.fruit_base = None
        self.predict_frames = 0
        self.range_source = "radius"
        # readiness T3.2 (H2): target-motion feed-forward, eq. (20). OFF by
        # default. ff_est filters the camera-compensated target position
        # (feedforward.py: why before the filter); last_qdot / last_Js are the
        # rate applied last frame and the Jacobian it was applied through.
        self.feedforward = False
        self.feedforward_min_hits = None
        self.ff_est = None
        self.ff_target = None
        self.last_qdot = self.last_Js = None
        self.ff_frames = 0
        self.ff_norms = []
        self.cmd_spread = FF.CommandSpread()
        # readiness T3.6: the last real detection of the managed target, for
        # holding it on its prediction through a short occlusion
        self.target_retention = False
        self._last_det = None
        self._last_det_t = None
        self.pred_frames = 0
        # readiness T3.4 (H3): which gain drives the law (gain_modes.py).
        # Structural, not live-tunable: it decides what is subscribed.
        self.declare_parameter("gain_mode", "live")
        self.declare_parameter("gain_topic", "/uncertainty_node/gain")
        self.gain_mode = str(self.get_parameter("gain_mode").value)
        if self.gain_mode not in GM.MODES:
            raise ValueError("gain_mode %r is not one of %s" % (self.gain_mode, GM.MODES))
        self.gains = []                  # recent ScheduledGain, as dicts
        self.gain_wait_since = None      # (stamp, t) first seen without a gain
        self.gain_stats = {}

        # Last frame's commanded image motion, which is what sizes this
        # frame's association gate - see _d_max.
        self.last_lam_eff = 0.0
        self.last_e_norm = 0.0
        self.last_dt = 0.0
        # Rolling record for the periodic summary - the loop rate, frame
        # interval and gain range are the three numbers that say whether this
        # law is running as designed, and they are cheap to keep.
        self.lam_eff_seen = []
        self.dt_seen = []
        self.ok_count = 0
        self.converged = False
        # Stamp of the last detection the CONTROL LAW acted on. The loop runs
        # far faster than the camera; see the gate in _tick().
        self.last_ctrl_stamp = None

        self.cmd = CommandPublisher(
            self, self.get_parameter("command_topic").value,
            self.get_parameter("command_interface").value)
        self.pub_conv = self.create_publisher(Bool, "~/converged", LATCHED_QOS)
        self.pub_state = self.create_publisher(String, "~/state", 1)
        INPUT_GUARD.install(self)
        # p_star in base_link, for RViz. It is the only part of this law with
        # a 3D meaning - the goal the fruit is being driven onto - and seeing
        # it move with the arm is what makes "the goal is not the principal
        # point" legible rather than a paragraph of comment.
        self.pub_goal = self.create_publisher(PointStamped, "~/goal_point", 1)
        # T3.1: the held radius, per change, for the bag (JSON).
        self.pub_rhold = self.create_publisher(String, "~/radius_hold", 10)
        # T3.1: the range the servo believed at the hand-off (convergence or
        # the occlusion latch, first per approach), with the camera pose, so
        # grasp_scorer can score it against ground truth. Published whether or
        # not radius_hold is on: H1 off vs on is the comparison.
        self.pub_handoff = self.create_publisher(String, "~/handoff", 10)
        self.pub_timing = self.create_publisher(String, "~/timing", 10)   # T5.2
        self.handoff_sent = False

        self.publish_debug = bool(
            self.get_parameter("publish_debug_image").value)
        self.dbg = (self.create_publisher(Image, "~/debug_image", 1)
                    if self.publish_debug else None)

        # LIVE GAIN TUNING, seeded with THIS law's own defaults so bringing a
        # second law up does not snap this one onto one gain. Gains are
        # buffered until the servo is idle - see servo_tuner.
        self.tuner = ServoTuner(self, TUNED, defaults={"lambda": 3.0})
        self.tracker.configure(self.tune["kf_meas_px"],
                               self.tune["kf_meas_r_px"],
                               self.tune["kf_accel_px_s2"],
                               self.tune["miss_tolerance"])
        # max_joint_rate defaults to max_joint_step * rate when it is left at
        # the table default, so the cap stays a property of the ARM rather
        # than of the frame rate. See the note where it is applied.
        if self.max_rate is None:
            self.max_rate = self.max_step * self.rate_hz

        # CAMERA_INFO IS LATCHED AT THE SOURCE, AND ONE SUBSCRIPTION IS NOT
        # ENOUGH. The detector publishes camera_info_used ONCE, with
        # TRANSIENT_LOCAL durability, when it decides where its intrinsics come
        # from. A VOLATILE subscriber that connects after that moment never
        # receives it -- ROS 2 delivers the retained sample only to a
        # subscriber that also asks for TRANSIENT_LOCAL. MEASURED: this node
        # started 40 s after the detector, self.K stayed None forever, and the
        # control loop returned at its first gate on every tick. Nothing in the
        # log said so, because "waiting for camera_info" is also what a healthy
        # startup looks like.
        #
        # But asking for TRANSIENT_LOCAL alone is not right either: a
        # TRANSIENT_LOCAL subscriber is INCOMPATIBLE with a VOLATILE publisher,
        # so pointing this at the bridge's raw /gemini305/color/camera_info would then
        # connect to nothing. Both are created: the volatile one carries live
        # updates from any publisher, the transient-local one retrieves the
        # retained sample from a latched one. _on_info only assigns K, so
        # receiving the same message twice is harmless.
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info, 1)
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info,
                                 LATCHED_QOS)
        self.create_subscription(PotatoDetectionArray, "~/detections",
                                 self._on_det, 1)
        if self.dbg is not None:
            # Only for the overlay - the control law never touches pixels it
            # did not get from the detector.
            self.create_subscription(Image, "~/image", self._on_img,
                                     SENSOR_QOS)
        # D-16 Option B phase 2: the arm's vocabulary, resolved once.
        self.joint_names = self._resolve_joints()

        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        if self.gain_mode != "live":
            from ua_ibvs_msgs.msg import ScheduledGain
            self.create_subscription(ScheduledGain, self.get_parameter("gain_topic").value,
                                     self._on_gain, 50)
            self.get_logger().info("ibvs: gain_mode=%s from %s (chi2 gate %.2f)"
                                   % (self.gain_mode, self.get_parameter("gain_topic").value,
                                      GM.CHI2_GATE))
        self.create_subscription(Bool, "~/enable", self._on_enable, 1)

        ok, detail = self.cmd.verify_against_controller_manager()
        if not ok:
            self.get_logger().fatal("ibvs: " + detail)
            raise SystemExit(2)
        self.get_logger().info("ibvs: command check: " + detail)

        self.create_timer(1.0 / max(self.rate_hz, 1.0), self._tick)
        self.create_timer(10.0, self._summary)
        self.get_logger().info(
            "ibvs_node up: lambda=%.2f damping=%.3f max_rate=%.2f rad/s "
            "interface=%s on %s enabled=%s jacobian_estimator=%s"
            % (self.lam, self.damping, self.max_rate, self.cmd.interface,
               self.cmd.topic, self.enabled, self.jest.mode))

    # ---------------------------------------------------------- callbacks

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

    def _on_info(self, m):
        self.K = np.array(m.k, dtype=np.float64).reshape(3, 3)
        self.img_wh = (int(m.width), int(m.height))

    def _on_enable(self, m):
        self.enabled = bool(m.data)
        # T3.1: the held radius belongs to one approach's target.
        if self.rhold is not None and (not self.radius_predict or not self.enabled):
            # T3.1: reset at both edges. D-85 (radius_predict): only when the
            # approach ENDS -- frames of the same fruit seen before the servo
            # was enabled stay (a fruit change is caught by position, below)
            self._radius_hold_log("reset (enable=%s)" % self.enabled)
            self.rhold.reset()
            self._hold_xyz = None
        self.handoff_sent = False
        if self.predict_frames:
            self.get_logger().info(
                "ibvs: radius_predict used the predicted radius on %d frames of this approach"
                % self.predict_frames)
        self.fruit_base, self.predict_frames = None, 0
        self._last_det = self._last_det_t = None
        self._ff_report("approach end" if not self.enabled else None)
        self.ff_est = None
        self.last_qdot = self.last_Js = None
        if not self.enabled:
            self.ok_count = 0
            self.converged = False
            self.tracker.reset()
            self.target_id = None
            # The occlusion latch is per-approach, not per-run. Leaving it set
            # would make the NEXT fruit's servo refuse to move on its first
            # frame, which looks exactly like a dead controller.
            self.latched = False
            self.latch_q = None
        # Each approach starts from the analytic matrix: the correction learnt
        # for one fruit, at one range and pose, is not evidence about the next.
        if self.jest.enabled:
            self.jest.reset("servo %s" % ("enabled" if self.enabled else "disabled"))
        self._jest_prev = None
        INPUT_GUARD.acknowledge(self)
        self.get_logger().info(
            "ibvs: %s" % ("ENABLED" if self.enabled else "disabled"))

    def _on_img(self, m):
        self.img = m

    def _on_gain(self, m):
        """T3.4: keep the last few frames' scheduled gains for stamp matching."""
        self.gains.append({
            "stamp_ns": m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec,
            "track": m.track_id, "u": m.u, "v": m.v, "lambda_unc": m.lambda_unc,
            "lambda_min": m.lambda_min, "lambda_max": m.lambda_max, "chi2": m.chi2,
            "confidence": m.confidence, "predicted": m.predicted})
        del self.gains[:-64]

    def _on_js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if not all(j in idx for j in self.joint_names):
            return
        self.q = np.array([m.position[idx[j]] for j in self.joint_names])
        self.input_joint_stamp = m.header.stamp.sec + m.header.stamp.nanosec*1e-9

    def _on_det(self, m):
        self.det = m
        if self.enabled and not m.detections and not self.can_predict_target():
            INPUT_GUARD.stop(self)

    # ------------------------------------------------- T3.6 target retention
    def _retention_max_age(self):
        """Longest prediction the law acts on, s. The tracker's process noise
        is a white acceleration of kf_accel_px_s2, so after t unseen seconds
        the prediction can be off by ~ a t^2 / 2; it is used only while that
        stays inside the convergence band pixel_tol: t <= sqrt(2 pixel_tol / a)
        (0.17 s at the defaults, about one frame at 6 Hz)."""
        return math.sqrt(2.0 * self.px_tol / max(self.tune["kf_accel_px_s2"], 1e-9))

    def can_predict_target(self):
        """True while a managed target that went unseen may be held on its
        prediction (servo_input_guard.fresh and _on_det ask this)."""
        if not (self.target_retention and self.managed_target and self._last_det is not None
                and self.det is not None):
            return False
        st = self.det.header.stamp
        age = st.sec + st.nanosec * 1e-9 - self._last_det_t
        return 0.0 <= age <= self._retention_max_age()

    def _predicted_detection(self):
        """The last real detection moved by the image motion the law's own
        commands caused since (the target is assumed still over <= 0.17 s);
        no depth (table_frame_valid false)."""
        import copy
        st = self.det.header.stamp
        age = st.sec + st.nanosec * 1e-9 - self._last_det_t
        d = copy.deepcopy(self._last_det)
        if self.last_Js is not None and self.last_qdot is not None:
            du, dv = (self.last_Js @ self.last_qdot)[:2] * age
            d.u_center += du
            d.v_center += dv
            d.u_min += du
            d.u_max += du
            d.v_min += dv
            d.v_max += dv
        d.table_frame_valid = False
        self.pred_frames += 1
        self.get_logger().info(
            "ibvs: target held on its prediction, unseen %.3f s <= max %.3f s (%d frames so far)"
            % (age, self._retention_max_age(), self.pred_frames), throttle_duration_sec=1.0)
        return d

    # -------------------------------------------------------------- gating
    def _d_max(self, lam_eff, e_norm, dt, r_exp):
        """Euclidean ceiling on how far a blob may move between frames.

        d_max = k_v*lambda_eff*|e|*dt + k_r*r_exp + d0

        The first term is how far the CONTROLLER just asked the image to move,
        which is the only principled scale for "expected motion"; the second
        allows a fruit's own width; d0 covers detector jitter at rest. It is
        applied on top of the chi-square gate so that a covariance which has
        grown during a long coast cannot open the gate without limit."""
        return (self.tune["k_v"] * lam_eff * e_norm * dt
                + self.tune["k_r"] * (r_exp or 0.0) + self.tune["d0"])

    def _pick(self, u_star, v_star, dt, lam_eff, e_norm, r_star):
        """Advance the tracker and return the detection for the held target.

        Re-picking the largest blob every tick makes the controller swap
        targets mid-approach whenever two fruit trade apparent size, which
        looks like an oscillating servo but is really an association bug. The
        target is a TRACK ID, held across frames and across misses."""
        if self.det is None:
            return None
        ds = list(self.det.detections)
        meas = [(d.u_center, d.v_center,
                 0.25 * ((d.u_max - d.u_min) + (d.v_max - d.v_min)))
                for d in ds]
        d_max = self._d_max(lam_eff, e_norm, dt, r_star)
        acquired, lost, failures = self.tracker.step(meas, dt, d_max)

        for tid, d_px, dmax, chi2 in failures:
            self.get_logger().warn(
                "ibvs: track %d assoc failed, d=%.1f > d_max=%.1f (chi2=%.1f > "
                "%.1f, lambda_eff=%.2f, dt=%.2f)"
                % (tid, d_px, dmax, chi2, T.CHI2_2DOF_99, lam_eff, dt),
                throttle_duration_sec=2.0)
        for tid in acquired:
            self.get_logger().info("ibvs: track %d acquired" % tid)
        for tid in lost:
            self.get_logger().info(
                "ibvs: track %d lost after %d misses"
                % (tid, self.tune["miss_tolerance"]))
        if self.target_id in lost:
            self.get_logger().warn(
                "ibvs: TARGET track %d lost; re-acquiring" % self.target_id)
            self.target_id = None

        if not self.tracker.tracks:
            return None

        if self.target_id is None or self.tracker.get(self.target_id) is None:
            # First pick: nearest the GOAL PIXEL, not the principal point.
            #
            # This is the image-plane form of the rule pbvs_node already uses
            # ("the fruit nearest the current jaw ... the arm should grab what
            # it is already reaching for"), and it has to be, for exactly the
            # reason spelled out where p_star is derived below: the goal pixel
            # is displaced from the lens axis by the eye offset, ~100 px on
            # this rig. Picking by the principal point therefore commits to
            # one fruit while the controller drives toward a goal sitting on
            # top of a DIFFERENT one.
            #
            # MEASURED at the home pose, three fruit at base y = +0.07/0/-0.07:
            # goal pixel u* = 417.5, the fruit image at u = 304 / 415 / 523.
            # The old rule picked u = 304 (47 px from the principal point)
            # while the centre fruit at u = 415 sat 2.4 px from the goal. The
            # servo then dragged that fruit 113 px across the frame, swept the
            # gripper through the centre fruit and knocked it off the plant to
            # (0.340, -0.261, 0.218), lost association ("target jumped >120
            # px"), and diverged - Z ran 0.25 m -> 1.27 m, cond(L@J) 172 ->
            # 3400, and the run timed out having never converged.
            tr = min(self.tracker.tracks,
                     key=lambda t: (t.uv[0] - u_star) ** 2 +
                                   (t.uv[1] - v_star) ** 2)
            if tr.id != self.target_id:
                self.get_logger().info(
                    "ibvs: target = track %d at (%.0f, %.0f), goal pixel "
                    "(%.0f, %.0f)" % (tr.id, tr.uv[0], tr.uv[1], u_star,
                                      v_star))
            self.target_id = tr.id
        else:
            tr = self.tracker.get(self.target_id)

        # Return the DETECTION associated with the held track, so the control
        # law keeps using measured pixels rather than filtered ones. When the
        # track is coasting there is no such detection this frame; the caller
        # sees None and holds, which is what miss_tolerance is for.
        if tr.misses > 0:
            self.get_logger().info(
                "ibvs: track %d coasting, miss %d/%d"
                % (tr.id, tr.misses, self.tune["miss_tolerance"]),
                throttle_duration_sec=2.0)
            return None
        if not ds:
            return None
        return min(ds, key=lambda d: (d.u_center - tr.uv[0]) ** 2 +
                                     (d.v_center - tr.uv[1]) ** 2)

    def _radius_for_range(self, d, r_px):
        """R for equation (3) on this frame: the held R_hat (T3.1) or the prior.

        Off (radius_hold:=false) this is exactly the prior, as before. On, a
        frame with valid depth that passes the visibility tests adds one
        Eq. (19) sample for the current target; the median replaces the prior
        once radius_hold_min_frames are in. The target key is the servo's
        track id, or "managed" when the sequencer names the target.
        """
        if not self.radius_hold:
            return self.fruit_r
        lo, hi = P.SPEC["fruit_radius_m"][3:5]
        if self.rhold is None or self.rhold.prior != self.fruit_r:
            self.rhold = RH.RadiusHold(self.fruit_r, self.radius_hold_min_frames, lo, hi)
        self.rhold.min_frames = int(self.radius_hold_min_frames)
        target = "managed" if self.managed_target else self.target_id
        held_before = self.rhold.estimate()
        r_hat, ok, why = None, False, "no_depth (table_frame_valid false)"
        if d.table_frame_valid and self.img_wh is not None:
            ok, why = RH.visible_enough(d.u_min, d.v_min, d.u_max, d.v_max,
                                        self.img_wh[0], self.img_wh[1],
                                        self.radius_hold_min_aspect)
            if ok:
                R_opt, p_cam = V.camera_pose(self.q)
                p = R_opt.T @ (np.array([d.table_x_m, d.table_y_m, d.table_z_m]) - p_cam)
                # the detector pushed the surface point by ITS fruit_radius_m,
                # which pick_place sets to the same cultivar value as this one
                z_s = RH.surface_range_from_centre_point(p, self.fruit_r)
                r_hat = None if z_s is None else RH.radius_from_depth(r_px, z_s, self.K[0, 0])
                if r_hat is None:
                    ok, why = False, "no_depth (surface range not recoverable)"
        if self.radius_predict and d.table_frame_valid:
            # D-85: the samples belong to ONE fruit. The detector restarts
            # tracks of the same fruit (D-72), so the id cannot say; its
            # position can: a point more than 1.5 radii from the hold's starts over.
            p_t = np.array([d.table_x_m, d.table_y_m, d.table_z_m])
            if (self._hold_xyz is not None
                    and np.linalg.norm(p_t - self._hold_xyz) > 1.5 * self.fruit_r):
                self._radius_hold_log("reset (target moved %.3f m: another fruit)"
                                      % float(np.linalg.norm(p_t - self._hold_xyz)))
                self.rhold.reset(target)
                self.fruit_base = None
            self._hold_xyz = p_t
        self.rhold.offer(target, r_hat, ok, why)
        held = self.rhold.estimate()
        if held is not None and held_before is None:
            self._radius_hold_log("HELD")
        return self.rhold.radius()

    def _radius_predicted(self, d, r_px, R):
        """D-85: the apparent radius the range and the radius error should use.

        A clean blob (inside the image, bbox aspect >= radius_hold_min_aspect)
        is used as measured, and refreshes the target's base-frame centre:
        pixel + range, the range from the depth point when valid, else from
        (3) with the held radius. A degraded blob -- clipped by the image
        border or partly hidden, so its size no longer measures the range --
        is replaced by r = fx * R_hat / Z_pred, Z_pred being the optical-axis
        depth of that stored centre from the camera's pose NOW (FK). The fruit
        is assumed not to have moved since its last clean frame. Needs the
        radius held (radius_hold) and one clean frame; otherwise r_px unchanged.
        """
        if not (self.radius_predict and self.radius_hold) or self.img_wh is None:
            return r_px
        if self.rhold is None or self.rhold.estimate() is None:
            return r_px
        ok, why = RH.visible_enough(d.u_min, d.v_min, d.u_max, d.v_max,
                                    self.img_wh[0], self.img_wh[1],
                                    self.radius_hold_min_aspect)
        R_opt, p_cam = V.camera_pose(self.q)
        fx, fy = self.K[0, 0], self.K[1, 1]
        if ok:
            if d.table_frame_valid:
                p = np.array([d.table_x_m, d.table_y_m, d.table_z_m])
            else:
                Z = V.estimate_depth_from_radius(r_px, self.K, R)
                if Z is None:
                    return r_px
                p = p_cam + R_opt @ (Z * np.array([(d.u_center - self.K[0, 2]) / fx,
                                                   (d.v_center - self.K[1, 2]) / fy, 1.0]))
            self.fruit_base = p if self.fruit_base is None else 0.5 * (self.fruit_base + p)
            return r_px
        if self.fruit_base is None:
            return r_px
        r_pred = RH.predicted_radius_px(fx, R, self.fruit_base, R_opt, p_cam)
        if r_pred is None:
            return r_px
        z_pred = fx * R / r_pred
        self.predict_frames += 1
        self.get_logger().info(
            "ibvs: radius_predict: blob degraded (%s), r %.1f px measured -> %.1f px predicted "
            "(R_hat %.4f m, Z_pred %.3f m)" % (why, r_px, r_pred, R, z_pred),
            throttle_duration_sec=1.0)
        return max(r_pred, 1.0)

    def _idle_radius_sample(self):
        """D-85: while the servo is disabled, a NEW frame of the managed
        target still calibrates its radius -- if the arm has not moved since
        the previous idle frame. The detection's 3-D point was built with the
        camera pose at the image stamp; (19) re-derives the range through the
        pose NOW, and the two agree only while the arm is still (0.3 m/s over
        a 0.2 s old frame would be 60 mm of range)."""
        if not (self.radius_predict and self.radius_hold and self.managed_target):
            return
        if self.det is None or not self.det.detections or self.K is None or self.q is None:
            return
        stamp = (self.det.header.stamp.sec, self.det.header.stamp.nanosec)
        if stamp == self._idle_stamp:
            return
        self._idle_stamp = stamp
        q = np.array(self.q, dtype=float)
        still = self._idle_q is not None and float(np.max(np.abs(q - self._idle_q))) < 2e-3
        self._idle_q = q
        if not still:
            return
        d = self.det.detections[0]
        r_px = max(0.25 * ((d.u_max - d.u_min) + (d.v_max - d.v_min)) + self.r_bias, 1.0)
        self._radius_for_range(d, r_px)

    def _radius_hold_log(self, event):
        """Publish and log the hold state (measured value and what it replaced)."""
        rep = self.rhold.report()
        rep["event"] = event
        rep["t"] = self.get_clock().now().nanoseconds * 1e-9
        self.pub_rhold.publish(String(data=json.dumps(rep)))
        if rep["R_hat_m"] is not None or event.startswith("HELD"):
            self.get_logger().info(
                "ibvs: radius_hold %s: target %s R_hat %s m (median of %d, IQR %s) "
                "vs prior %.4f m; rejected %s"
                % (event, rep["target"],
                   "%.4f" % rep["R_hat_m"] if rep["R_hat_m"] is not None else "-",
                   rep["n"], "%.4f" % rep["spread_m"] if rep["spread_m"] is not None else "-",
                   rep["prior_m"], rep["rejected"]))

    def _feedforward(self, d, r_px, Js, dt):
        """T3.2: the target term of Eq. (20) for this frame, or None.

        s_dot_t from a constant-velocity filter on the target's image position
        minus the camera-induced displacement of the commands applied so far
        (feedforward.TargetVelocity). One estimator per target (track id, or
        "managed" when the sequencer names it); None until it has
        feedforward_min_hits frames.
        """
        target = "managed" if self.managed_target else self.target_id
        if self.ff_est is None or target != self.ff_target:
            self.ff_est = FF.TargetVelocity(self.tune["kf_meas_px"], self.tune["kf_accel_px_s2"])
            self.ff_target = target
            self.last_qdot = None
        cam = (None if self.last_qdot is None or self.last_Js is None
               else self.last_Js @ self.last_qdot * dt)
        s_dot_t, hits = self.ff_est.update(d.u_center, d.v_center, dt, cam)
        if hits < self.feedforward_min_hits:
            return None
        self.ff_frames += 1
        self.ff_norms.append(float(np.linalg.norm(s_dot_t)))
        return FF.feedforward_vector(s_dot_t, Js.shape[0])

    def _ff_report(self, why):
        """Log the H2 (and H3) numbers for the approach that just ended."""
        if why is not None and self.gain_stats:
            self.get_logger().info("ibvs: %s: gain_mode=%s frames %s"
                                   % (why, self.gain_mode, self.gain_stats))
        self.gain_stats = {}
        sd = self.cmd_spread.std()
        if why is not None and sd is not None:
            self.get_logger().info(
                "ibvs: %s: command SD per joint %s rad/s over %d commands; "
                "feedforward=%s applied on %d frames, |s_dot_t| median %s px/s"
                % (why, np.round(sd, 4).tolist(), len(self.cmd_spread.rates),
                   self.feedforward, self.ff_frames,
                   "%.1f" % float(np.median(self.ff_norms)) if self.ff_norms else "-"))
        self.cmd_spread.reset()
        self.ff_frames = 0
        self.ff_norms = []

    def _publish_handoff(self, event, d, r_px, R, Z_radius):
        """T3.1: what the servo believed about range when it handed over.

        Z_radius_m is equation (3) with the R in use; Z_depth_m is the
        detection's depth point on the optical axis when depth was valid. The
        camera pose is the one this law used (FK of /joint_states), in
        base_link. Ground truth is NOT read here -- grasp_scorer does that.
        """
        if self.handoff_sent:
            return
        self.handoff_sent = True
        R_opt, p_cam = V.camera_pose(self.q)
        z_depth = None
        if d.table_frame_valid:
            z_depth = float((R_opt.T @ (np.array([d.table_x_m, d.table_y_m, d.table_z_m])
                                        - p_cam))[2])
        rec = {"event": event, "t": self.get_clock().now().nanoseconds * 1e-9,
               "node": self.get_name(), "target": self.target_id,
               "u": float(d.u_center), "v": float(d.v_center), "r_px": float(r_px),
               "fx": float(self.K[0, 0]), "fy": float(self.K[1, 1]),
               "cx": float(self.K[0, 2]), "cy": float(self.K[1, 2]),
               "R_used_m": float(R), "R_prior_m": float(self.fruit_r),
               "radius_hold": bool(self.radius_hold),
               "Z_radius_m": None if Z_radius is None else float(Z_radius),
               "Z_depth_m": z_depth,
               # D-86: the range the law itself was using on this frame
               "range_source": self.range_source,
               "Z_used_m": self._range_used(z_depth, Z_radius),
               "goal_px": [float(v) for v in getattr(self, "_goal_px", (0.0, 0.0))],
               "predict_frames": int(self.predict_frames),
               "cam_p_base": p_cam.tolist(), "cam_R_base": R_opt.tolist(),
               "hold": self.rhold.report() if self.rhold is not None else None}
        self.pub_handoff.publish(String(data=json.dumps(rec)))
        self.get_logger().info(
            "ibvs: HANDOFF (%s) Z_radius %s m with R %.4f m (prior %.4f), Z_depth %s"
            % (event, "%.4f" % Z_radius if Z_radius is not None else "none", R, self.fruit_r,
               "%.4f m" % z_depth if z_depth is not None else "none"))

    def _range_used(self, z_depth, Z_radius):
        """The range this law used at the hand-off: pure IBVS ranges on the
        radius; hybrid_node overrides (stereo, or the fused value)."""
        return None if Z_radius is None else float(Z_radius)

    def _range_feature(self, d, r_px, r_star, Z):
        """The third task feature: how far away the fruit is. (error, 1x6 row).

        PURE IBVS TAKES RANGE FROM THE APPARENT RADIUS and never from a depth
        sensor -- that is what makes this law image-based, and it is the whole
        reason it still works inside the stereo depth floor and across matching
        gaps, where PBVS goes blind. The error is in PIXELS (r - r*), and the row is the area
        interaction matrix.

        Overridden by hybrid_node, which uses metric stereo depth while that
        depth is valid and falls back to exactly this when it is not. Both
        express the SAME goal, so the switch changes which sensor measures the
        distance, never where the target is.
        """
        return (r_px - r_star,
                V.interaction_matrix_area(d.u_center, d.v_center, Z, r_px,
                                          self.K))

    def _jacobian_update(self, e):
        """Broyden / RLS step from the previous commanded frame to this one.

        de and dq are both MEASURED: de from the two detections, dq from
        joint_states. The analytic matrix of the previous frame is the one the
        step was taken under, so it is the one the prediction uses (D-03:
        normalise by the applied step, not by a commanded rate times dt).
        """
        prev = self._jest_prev
        if prev is None:
            return
        frame0, e0, q0, Js0, tid0, mode0, ff0 = prev
        if frame0 != self._ctrl_frame - 1:
            return                       # a skipped frame broke the pair
        if tid0 != self.target_id:
            why = self.jest.reset("target changed %s -> %s" % (tid0, self.target_id))
            self.get_logger().info("ibvs jacobian estimator reset: " + why)
            self._jest_prev = None
            return
        mode = getattr(self, "_last_mode", None)
        if mode0 != mode:
            # hybrid_node: the third row switched between the radius task and
            # the stereo range task, so the learnt third row means something else.
            why = self.jest.reset("range feature %s -> %s" % (mode0, mode))
            self.get_logger().info("ibvs jacobian estimator reset: " + why)
            self._jest_prev = None
            return
        de = e - e0
        if ff0 is not None:
            # H2 on: part of de is the target moving, not the arm (Eq. 20's
            # s_dot_t). Remove it; feedforward_vector already spans e's rows.
            de = de - ff0[:de.shape[0]] * self.last_dt
        r = self.jest.update(de, np.asarray(self.q, dtype=float) - q0, Js0)
        if r.reset:
            self.get_logger().warn("ibvs jacobian estimator reset: " + r.reason,
                                   throttle_duration_sec=1.0)
        elif not r.updated:
            self.get_logger().debug("ibvs jacobian estimator skipped: " + r.reason)

    def _summary(self):
        """The three numbers that say whether the law ran as designed."""
        if not self.dt_seen:
            return
        dts = np.array(self.dt_seen)
        lams = np.array(self.lam_eff_seen)
        self.get_logger().info(
            "ibvs over %d frames: dt %.3f..%.3f s (mean %.3f, %.2f Hz) | "
            "lambda_eff %.2f..%.2f (lambda=%.2f) | tracks=%d target=%s"
            % (dts.size, dts.min(), dts.max(), dts.mean(), 1.0 / dts.mean(),
               lams.min(), lams.max(), self.lam, len(self.tracker.tracks),
               self.target_id))
        self.dt_seen = []
        self.lam_eff_seen = []
        if self.jest.enabled:
            self.get_logger().info("ibvs jacobian estimator: " + self.jest.summary())

    def _say(self, text):
        self.pub_state.publish(String(data=text))

    def _singularity_recovery(self, Js, L, sigma_min, cond, dt, d, Z):
        """Execute a small null-space motion to improve conditioning.

        When the feature Jacobian Js (3x5) is near-singular, we search the
        null space of Js for a joint velocity that increases sigma_min.
        The null space projector is N = I - J+ J. We use gradient ascent on
        the manipulability measure (sigma_min) within this null space.

        This is safe because:
        1. Motion is in the null space of the image task, so image features
           are preserved (to first order)
        2. Joint velocity and step are clamped to limits
        3. The motion is small and bounded
        4. Camera bar collision with pedestal is checked via safe_step
        """
        # Compute damped pseudo-inverse and null-space projector
        Jp = V.damped_pinv(Js, self.damping)
        N = np.eye(Js.shape[1]) - Jp @ Js  # 5x5, rank 2

        # Gradient of sigma_min w.r.t. joint angles (finite difference)
        # sigma_min = smallest singular value of Js(q)
        # We approximate grad by perturbing each joint slightly
        eps = 1e-4
        grad = np.zeros(Js.shape[1])
        for i in range(Js.shape[1]):
            dq_pert = np.zeros(Js.shape[1])
            dq_pert[i] = eps
            q_pert = self.q + dq_pert
            # Same L the main loop built (it is a function of the image
            # measurement, not of q), times the PERTURBED arm Jacobian. Leaving
            # the Jacobian out compares sigma_min of a 3x6 px/m matrix with
            # sigma_min of the 3x5 px/rad one: the same huge constant for every
            # joint, i.e. a step along (1,1,1,1,1) that has nothing to do with
            # conditioning and drives the fruit out of view.
            Js_pert = L @ V.camera_jacobian(q_pert)
            _, s_min_pert, _ = V.manipulability(Js_pert)
            grad[i] = (s_min_pert - sigma_min) / eps

        # Project gradient into null space
        dq_recovery = N @ grad

        # Scale to recovery gain and max step
        gain = self.tune.get("singularity_recovery_gain", 0.5)
        max_step = self.tune.get("singularity_recovery_max_step", 0.02)
        dq_recovery = dq_recovery * gain * dt

        # Clamp step size
        norm = np.linalg.norm(dq_recovery)
        if norm > max_step:
            dq_recovery = dq_recovery * (max_step / norm)

        # Apply recovery step with safety checks
        q_new, ok, why = V.safe_step(self.q, dq_recovery, max_step)
        if ok:
            self.cmd.publish(self.q, q_new, dt)
            self._recovery_pending = (sigma_min, min(norm, max_step))
            self.get_logger().info(
                "ibvs: singularity recovery step applied, sigma_min %.2f -> (predicted increase), "
                "step_norm=%.4f rad" % (sigma_min, norm),
                throttle_duration_sec=1.0)
        else:
            self.get_logger().warn(
                "ibvs: singularity recovery step refused: %s" % why,
                throttle_duration_sec=2.0)

    # ---------------------------------------------------------------- loop
    def _tick(self):
        # SAY WHAT IS MISSING. Returning silently here is indistinguishable
        # from a healthy node with nothing to do, and it cost two full
        # bring-ups to find that the camera_info subscription was the one at
        # fault. Every other refusal in this workspace prints the measured
        # value and the threshold; a precondition should at least print itself.
        if self.K is None or self.q is None:
            missing = []
            if self.K is None:
                missing.append("camera_info on "
                               + self.resolve_topic_name("~/camera_info"))
            if self.q is None:
                missing.append("joint_states carrying " + str(self.joint_names))
            self._say("waiting for " + " and ".join(missing))
            self.get_logger().warn("ibvs: waiting for %s" % " and ".join(missing),
                                   throttle_duration_sec=5.0)
            return
        self.tuner.apply_if_safe(idle=not self.enabled)
        if not self.enabled:
            self._idle_radius_sample()
            return

        if not INPUT_GUARD.fresh(self):
            return

        # ============ ACT ONCE PER NEW FRAME, NOT ONCE PER TICK ============
        # This timer runs at rate_hz (20) but the camera renders at 4-6 Hz,
        # so without this gate the SAME measurement drives three or four
        # commands. The arm moves after the first one, and the next two
        # correct an error that has already been corrected - the loop
        # integrates its own stale data and overshoots.
        #
        # MEASURED on this Jetson: from home with e_uv = (-5.0, +20.4) px, a
        # correct and quite small error, the same frame was reused for eleven
        # ticks while base_y swung -2.096 -> -0.971 rad in four seconds. That
        # drove the fruit off the top of the frame, detections stopped, and the
        # arm froze where it stood. The identical code converged in 1.4-2.5 s
        # when run standalone, because there the camera managed a full 6 Hz and
        # each frame was reused only ~3 times instead of ~5: the law was
        # marginally stable and the extra load of the recorder and the marker
        # node was enough to tip it over. A control loop whose stability
        # depends on how many other nodes are running is not stable, it is
        # lucky.
        #
        # Commands stop being emitted between frames, which costs nothing: the
        # controller holds its last setpoint.
        stamp = self.det.header.stamp if self.det is not None else None
        if stamp is None or stamp == self.last_ctrl_stamp:
            return
        # T3.4: under replaced/gated, give the uncertainty node's gain for
        # THIS frame up to half a frame interval to arrive (past that, the
        # next frame is nearer than this one). Not consumed while waiting.
        if self.gain_mode != "live":
            sns = stamp.sec * 1_000_000_000 + stamp.nanosec
            now = self.get_clock().now().nanoseconds * 1e-9
            if not GM.has_stamp(self.gains, sns):
                if self.gain_wait_since is None or self.gain_wait_since[0] != sns:
                    self.gain_wait_since = (sns, now)
                if now - self.gain_wait_since[1] < 0.5 * max(self.last_dt, 1.0 / 60.0):
                    return
        # Real elapsed time between the frames actually acted on, so the step
        # size no longer depends on rate_hz OR on what the camera happens to be
        # managing. Clamped because a first frame, or a dropped one, must not
        # turn into a single enormous step.
        dt = (0.0 if self.last_ctrl_stamp is None
              else (Time.from_msg(stamp)
                    - Time.from_msg(self.last_ctrl_stamp)).nanoseconds * 1e-9)
        dt = min(max(dt, 1.0 / 60.0), 0.5)
        self.last_ctrl_stamp = stamp
        self.last_dt = dt
        self._ctrl_frame += 1

        # THE GOAL PIXEL IS NOT THE PRINCIPAL POINT.
        # Driving the blob to (cx, cy) centres the fruit on the LEFT EYE's
        # optical axis, and the jaw is nowhere near that axis: the eye sits
        # CAM_EYE_Y (half the stereo baseline, gemini305.yaml) off camera_link's
        # centre line, and the mount adds CAM_OFF on top. Servoing to (cx, cy)
        # therefore converges perfectly and then grasps thin air beside the
        # fruit. Measured against ground truth on a converged pre-grasp, with
        # an earlier camera whose eye sat 0.060 m off centre: the jaw ended
        # 0.0788 m from the fruit, of which only 0.0125 m was along the
        # approach and 0.0778 m was LATERAL, +0.0654 of it in y - the eye
        # offset, almost exactly.
        #
        # The honest goal is the pose from which the open-loop advance lands
        # the jaw ON the fruit:
        #     p* = jaw(q) + advance * tool_axis(q)
        # with advance = pregrasp_jaw_dist_m, the same number the sequencer
        # flies. Project p* into the left-eye image and servo the blob to THAT
        # pixel, and to the radius it subtends at that depth. Both move with q,
        # which is correct - the goal is defined relative to the gripper, not
        # to the lens.
        p_star = (K.jaw_position(self.q, self.gripper_len)
                  + self.pregrasp_jaw * K.tool_axis(self.q))
        R_opt, p_cam = V.camera_pose(self.q)
        p_star_cam = R_opt.T @ (p_star - p_cam)
        if p_star_cam[2] < 1e-3:
            self._say("goal point behind the camera")
            self.ok_count = 0
            return
        fx, fy = self.K[0, 0], self.K[1, 1]
        u_star = self.K[0, 2] + fx * p_star_cam[0] / p_star_cam[2]
        v_star = self.K[1, 2] + fy * p_star_cam[1] / p_star_cam[2]
        r_star = fx * self.fruit_r / p_star_cam[2]
        self._goal_px = (u_star, v_star)

        gp = PointStamped()
        gp.header.stamp = self.get_clock().now().to_msg()
        gp.header.frame_id = "base_link"
        gp.point.x, gp.point.y, gp.point.z = (float(p_star[0]),
                                              float(p_star[1]),
                                              float(p_star[2]))
        self.pub_goal.publish(gp)

        # AFTER the goal pixel, because that is what the first pick is scored
        # against - see _pick. The gate is sized by the motion the controller
        # commanded LAST frame, which is what the image has had time to do.
        d = (self.det.detections[0] if self.managed_target and self.det.detections else
             None if self.managed_target else
             self._pick(u_star, v_star, dt, self.last_lam_eff, self.last_e_norm, r_star))
        if self.managed_target:
            if d is not None:
                self._last_det = d
                self._last_det_t = stamp.sec + stamp.nanosec * 1e-9
            elif self.can_predict_target():
                d = self._predicted_detection()
        if d is None:
            INPUT_GUARD.stop(self)
            self._say("no detection")
            self.ok_count = 0
            self._publish_debug(u_star, v_star, r_star, None)
            return

        # Apparent radius from blob area, which survives partial occlusion by
        # a leaf far better than a bounding-box width does. Corrected for the
        # sub-pixel silhouette loss BEFORE anything uses it, so the range, the
        # error and the interaction matrix all see one unbiased radius.
        r_px = 0.25 * ((d.u_max - d.u_min) + (d.v_max - d.v_min))
        r_px = max(r_px + self.r_bias, 1.0)
        # T3.1 (H1): this fruit's own radius once held, else the prior; the
        # goal radius r_star is rebuilt with the same R so (3) and the goal agree.
        R = self._radius_for_range(d, r_px)
        if R != self.fruit_r:
            r_star = fx * R / p_star_cam[2]
        self.range_radius_m = R
        # D-85: a degraded blob's size is predicted, not measured (off by default)
        r_px = self._radius_predicted(d, r_px, R)
        Z = V.estimate_depth_from_radius(r_px, self.K, R)

        # ==================== OCCLUSION LATCH ====================
        # On the wrist mount the gripper occupies the bottom of the frame
        # (finger root at v = 340 of 360 at the pre-grasp standoff), and as the
        # arm closes the last few centimetres the fingers swing up over the
        # fruit. Visual feedback does not degrade gracefully there: the blob is
        # clipped from below, its area drops, and the radius-based range
        # Z = fx*R/r reads FURTHER AWAY exactly when the arm should be
        # stopping. Servoing on that drives into the fruit.
        #
        # So past latch_dist the last good estimate is frozen, convergence is
        # declared, and the sequencer's open-loop advance finishes the job from
        # a pose that was measured while the view was still clean.
        if not self.latched and Z is not None and Z < self.latch_dist:
            self.latched = True
            self.latch_q = np.array(self.q, copy=True)
            self.get_logger().info(
                "ibvs: OCCLUSION LATCH at Z=%.3f m < %.3f m - freezing visual "
                "feedback, approach completes open-loop from q=%s "
                "(e_uv=(%+.1f,%+.1f) px at latch)"
                % (Z, self.latch_dist, np.round(self.latch_q, 4),
                   d.u_center - u_star, d.v_center - v_star))
            if self.rhold is not None:
                # T3.1: the radius that ranged the hand-off, for the GT check
                self._radius_hold_log("LATCH Z=%.4f m with R=%.4f m" % (Z, R))
            self._publish_handoff("latch", d, r_px, R, Z)
            if not self.converged:
                self.converged = True
                self.pub_conv.publish(Bool(data=True))
        if self.latched:
            self._say("LATCHED (Z=%.3f < %.3f) holding last pose"
                      % (Z if Z else -1.0, self.latch_dist))
            self._publish_debug(u_star, v_star, r_star, d)
            return

        # THE RANGE FEATURE IS THE ONE PART OF THIS LAW THAT VARIES BY METHOD,
        # and it is the ONLY part hybrid_node overrides. Factoring it out is
        # not a refactor for tidiness: the alternative was a second copy of
        # this whole 260-line loop, which would agree with this one on the day
        # it was written and disagree forever after with nothing to detect it
        # -- the same argument potato_arm_vel.xacro's header makes about
        # forking the Gazebo layer. IBVS's implementation below is EXACTLY the
        # arithmetic that was inline here before, so this law is unchanged.
        # Recorded as D-25 in docs/ua_ibvs/DESIGN_DECISIONS.md.
        e_range, L_range = self._range_feature(d, r_px, r_star, Z)

        e = np.array([d.u_center - u_star,
                      d.v_center - v_star,
                      e_range])

        L = np.vstack([
            V.interaction_matrix_point(d.u_center, d.v_center, Z, self.K),
            L_range])
        J = V.camera_jacobian(self.q)
        Js = L @ J                                   # 3x5, pixels per rad
        Js_an = Js                                   # analytic, kept for the estimator
        if self.jest.enabled:
            self._jacobian_update(e)
            Js = self.jest.estimate(Js_an)           # J_hat = J_an + D

        # ==================== ADAPTIVE GAIN (Phase 4) ====================
        # Adaptive lambda formula:
        #   lambda(e) = (lambda_0 - lambda_inf) * exp(-(lambda_dot_0 / (lambda_0 - lambda_inf)) * ||e||) + lambda_inf
        #
        # lambda_0: gain at zero error (high, for fast final approach)
        # lambda_inf: gain at large error (low, to avoid saturation and feature loss)
        # lambda_dot_0: slope at zero error
        #
        # When adaptive is disabled, fall back to constant lambda with step_frac cap.
        e_norm = float(np.linalg.norm(e))

        # report (13) capped by step_frac -- servo_law.gain, shared with the
        # C1 kinematic study so the two cannot drift
        lam_eff = servo_law.gain(e_norm, dt, r_px, self.lam, self.lam_0, self.lam_inf,
                                 self.lam_dot_0, self.lam_adaptive, self.tune["step_frac"])

        if abs(lam_eff - (self.lam_adaptive and self.lam_0 or self.lam)) > 0.10 * (self.lam_adaptive and self.lam_0 or self.lam):
            self.get_logger().info(
                "ibvs: lambda_eff=%.3f (adaptive=%s, lambda_0=%.2f, lambda_inf=%.2f, lambda_dot_0=%.2f, |e|=%.1f px, dt=%.3f s, r=%.1f px)"
                % (lam_eff, self.lam_adaptive, self.lam_0 if self.lam_0 else 0, self.lam_inf if self.lam_inf else 0, self.lam_dot_0 if self.lam_dot_0 else 0, e_norm, dt, r_px),
                throttle_duration_sec=1.0)
        self.last_lam_eff = lam_eff
        self.last_e_norm = e_norm
        if self.gain_mode != "live":
            # T3.4: the gain under test, matched by stamp and target pixel
            g = GM.match(self.gains, stamp.sec * 1_000_000_000 + stamp.nanosec,
                         (d.u_center, d.v_center), r_px)
            lam_mode, note = GM.apply(self.gain_mode, lam_eff, g)
            # counted by outcome; the note carries the per-frame numbers
            key = ("no_gain" if g is None else "held" if lam_mode is None
                   else "scaled" if lam_mode < lam_eff - 1e-12 else "unchanged")
            self.gain_stats[key] = self.gain_stats.get(key, 0) + 1
            if key == "scaled":
                self.get_logger().info("ibvs: %s" % note, throttle_duration_sec=1.0)
            if lam_mode is None:
                self._say("GAIN %s" % note)
                self.get_logger().warn("ibvs: %s" % note, throttle_duration_sec=2.0)
                self.ok_count = 0
                self._publish_debug(u_star, v_star, r_star, d)
                return
            if self.gain_mode == "replaced" and dt > 1e-6 and e_norm > 1e-6:
                # the step_frac cap is a guard and still bounds every arm
                lam_mode = min(lam_mode, self.tune["step_frac"] * r_px / (e_norm * dt))
            lam_eff = lam_mode
            self.last_lam_eff = lam_eff
        self.lam_eff_seen.append(lam_eff)
        self.dt_seen.append(dt)

        # ==================== FEATURE-LOSS GUARD (Phase 4) ====================
        # If feature is near image edge, reduce gain or hold to avoid losing track.
        # Image center is at (cx, cy), margin is feature_margin_px from edge.
        if (self.image_guards and self.feature_margin_px is not None
                and self.feature_backoff_gain is not None):
            # image size from the principal point (centred; check_sim verifies it)
            factor, min_margin = image_guards.feature_guard_factor(
                d.u_center, d.v_center, self.K[0, 2] * 2, self.K[1, 2] * 2,
                self.feature_margin_px, self.feature_backoff_gain)
            if factor != 1.0:
                lam_eff *= factor
                self.get_logger().info(
                    "ibvs: feature-loss guard active (margin=%.1f px < %.1f px), gain *= %.2f"
                    % (min_margin, self.feature_margin_px, factor),
                    throttle_duration_sec=1.0)

        # ==================== SINGULARITY GATE ====================
        # sigma_min is the gain of the worst-conditioned task direction, in
        # px/rad. Near a singularity the damped inverse quietly asks for
        # enormous joint motion to move the feature that way; the damping
        # bounds it, but the arm then crawls in that direction while looking
        # healthy. Refusing to drive is the honest response.
        w_manip, sigma_min, cond = V.manipulability(Js)
        # MEASURED outcome of the previous recovery step: the step is chosen on
        # a predicted gradient, so report what sigma_min actually did.
        prev = getattr(self, "_recovery_pending", None)
        if prev is not None:
            self._recovery_pending = None
            self._recovery_steps = getattr(self, "_recovery_steps", 0) + 1
            self.get_logger().info(
                "ibvs: singularity recovery result #%d: sigma_min %.3f -> %.3f "
                "px/rad measured (%+.3f), gate %.2f, step_norm=%.4f rad"
                % (self._recovery_steps, prev[0], sigma_min,
                   sigma_min - prev[0], self.manip_min, prev[1]),
                throttle_duration_sec=0.5)
        if sigma_min < self.manip_min:
            # Track target velocity to detect if target is stationary
            target_stationary = True
            if hasattr(self, '_prev_target_uv') and self._prev_target_uv is not None:
                target_vel_px = np.linalg.norm(
                    np.array([d.u_center, d.v_center]) - self._prev_target_uv) / max(dt, 1e-6)
                target_stationary = target_vel_px < self.tune.get("target_stationary_px_s", 2.0)
            self._prev_target_uv = np.array([d.u_center, d.v_center])

            # SINGULARITY RECOVERY: if target is stationary and recovery is
            # enabled, execute a small null-space motion to improve conditioning
            # instead of holding pose indefinitely. The null-space projector
            # N = I - J+ J gives joint directions that don't affect the image.
            # We search for a joint velocity in this space that increases
            # sigma_min by gradient ascent on the manipulability measure.
            recovery_enabled = self.tune.get("singularity_recovery_enabled", True)
            if target_stationary and recovery_enabled:
                self._singularity_recovery(Js, L, sigma_min, cond, dt, d, Z)
                self._publish_debug(u_star, v_star, r_star, d)
                return

            self.get_logger().warn(
                "ibvs: NEAR-SINGULAR, sigma_min=%.2f < %.2f px/rad (cond=%.0f, "
                "w=%.3g) - holding pose and waiting for the target to move out "
                "of it" % (sigma_min, self.manip_min, cond, w_manip),
                throttle_duration_sec=2.0)
            self.ok_count = 0
            self._say("SINGULAR sigma_min=%.2f<%.2f cond=%.0f"
                      % (sigma_min, self.manip_min, cond))
            self._publish_debug(u_star, v_star, r_star, d)
            return

        # ============ FEED-FORWARD THE ROLL, THEN TASK-PRIORITY ============
        # q5 is measured, so any image motion its own commanded roll will cause
        # is known in advance and has no business in the error.
        e_ctrl = e.copy()
        if self.roll_feedforward and abs(self.grasp_roll - self.q[4]) > 1e-4:
            dq5_ff = self.roll_gain * (self.grasp_roll - self.q[4]) * dt
            duv = V.roll_image_disturbance(self.q, (d.u_center, d.v_center),
                                           Z, self.K, dq5_ff)
            e_ctrl[0] -= duv[0]
            e_ctrl[1] -= duv[1]

        # PRIMARY: the image error, over all five joints. Eq. (15b) (D-68): a
        # joint driving into its limit is faded out and the others carry it.
        self.last_lam_eff = lam_eff        # after the feature-loss guard (T2.2)
        ff = self._feedforward(d, r_px, Js, dt) if self.feedforward else None
        rhs = -(lam_eff * e_ctrl if ff is None else lam_eff * e_ctrl + ff) * dt
        Jp, w_lim = V.limit_avoiding_pinv(
            Js, rhs, self.q, self.damping, self.cmd.margin,
            float(self.joint_limit_zone))
        if np.any(w_lim < 1.0):
            self.get_logger().info(
                "ibvs: joint-limit weighting w=%s (q=%s, zone %.2f rad, margin %.3f rad)"
                % (np.round(w_lim, 2).tolist(), np.round(self.q, 3).tolist(),
                   float(self.joint_limit_zone), self.cmd.margin),
                throttle_duration_sec=2.0)
        # Eq. (20) when ff is set: q_dot = Js^+ (-lambda e - s_dot_t)
        dq = Jp @ rhs

        # SECONDARY: grasp roll, projected into the null space so it can never
        # disturb the primary task. rank(N) is 2 here.
        N = np.eye(5) - Jp @ Js
        dq_roll = np.zeros(5)
        dq_roll[4] = self.roll_gain * (self.grasp_roll - self.q[4]) * dt
        dq = dq + N @ dq_roll

        # ==================== CAMERA VELOCITY SATURATION (Phase 4) ====================
        # Cap the feature's image velocity, Js @ dq / dt, so fast motion cannot
        # throw the fruit out of view. Implements readiness T2.2. It used to sit
        # ABOVE the line that computes dq, where it could only have raised
        # UnboundLocalError -- and never did, because its parameter was never
        # mapped onto this attribute (defect #3). It must act on the FINAL dq.
        if self.image_guards and self.camera_v_max_px_s is not None and dt > 1e-6:
            scale, v_cam_norm = image_guards.camera_velocity_scale(
                Js, dq, dt, self.camera_v_max_px_s)
            if scale < 1.0:
                dq = dq * scale
                self.get_logger().info(
                    "ibvs: camera velocity saturation (%.1f > %.1f px/s), scale=%.2f"
                    % (v_cam_norm, self.camera_v_max_px_s, scale),
                    throttle_duration_sec=1.0)

        q_new, ok, why = V.safe_step(self.q, dq, self.max_rate * dt)
        if not ok:
            self.get_logger().warn("ibvs: step refused (%s)" % why,
                                   throttle_duration_sec=2.0)

        # Five values: wrist_rot is a controlled joint, not a constant.
        self.cmd.publish(self.q, q_new, dt)
        if self.jest.enabled:
            # ff: the target's own image velocity this frame (H2), px/s, or
            # None. The next update removes the target's motion from the
            # measured error change, so the estimator learns only what the
            # ARM's step did to the image.
            self._jest_prev = (self._ctrl_frame, e.copy(),
                               np.array(self.q, dtype=float, copy=True),
                               Js_an.copy(), self.target_id,
                               getattr(self, "_last_mode", None),
                               None if ff is None else np.asarray(ff, dtype=float).copy())
        # readiness T5.2: when the command for this frame left, wall clock
        self.pub_timing.publish(String(data=json.dumps(dict(
            stamp_ns=stamp.sec * 1_000_000_000 + stamp.nanosec, t_cmd=time.time()))))
        # T3.2: the rate applied this frame -- next frame's camera-motion term
        # and the H2 command-spread metric
        self.last_qdot = (np.asarray(q_new) - self.q) / dt
        self.last_Js = Js
        self.cmd_spread.add(self.last_qdot)

        done = (abs(e[0]) < self.px_tol and abs(e[1]) < self.px_tol
                and abs(e[2]) < self.r_tol)

        # settle_ticks means what it says - six INDEPENDENT frames, about a
        # second at 6 Hz - because the gate at the top of the loop guarantees
        # one iteration per frame. Counting ticks previously made it "two
        # measurements", short enough that a transient could satisfy it:
        # measured, e_v ran 22.1 -> 17.1 -> -4.0 px as the arm swung and the
        # -4.0 frame, held across six ticks, declared CONVERGED 0.23 s in at a
        # pose 20 mm below and 49 mm short of the fruit. The sequencer then
        # flew its fixed advance from there and pushed the fruit out of the
        # truss.
        self.ok_count = self.ok_count + 1 if done else 0
        newly = self.ok_count >= self.settle_ticks
        if newly != self.converged:
            self.converged = newly
            self.pub_conv.publish(Bool(data=self.converged))
            if newly:
                self._publish_handoff("converged", d, r_px, R, Z)
        self._say("e_uv=(%+.1f,%+.1f)px e_r=%+.1fpx Z~%.3f cond=%.1f lam=%.2f "
                  "dt=%.3f trk=%s %s"
                  % (e[0], e[1], e[2], Z, np.linalg.cond(Js), lam_eff, dt,
                     self.target_id, "CONVERGED" if self.converged else ""))
        self._publish_debug(u_star, v_star, r_star, d)

    # ------------------------------------------------------------- overlay
    def _publish_debug(self, u_star, v_star, r_star, sel):
        """Overlay the TRACKER's view: every track, its KF prediction, the
        held target and the goal pixel. Per-blob n / solidity / verdict live on
        the DETECTOR's debug image instead - they are computed there, from the
        depth image this node never sees."""
        if self.dbg is None or not self.dbg.get_subscription_count():
            return
        if self.img is None or not HAVE_CV2:
            return
        m0 = self.img
        if m0.encoding not in ("rgb8", "bgr8"):
            return
        vis = np.frombuffer(m0.data, dtype=np.uint8).reshape(
            m0.height, m0.width, 3).copy()
        if m0.encoding == "bgr8":
            vis = vis[..., ::-1].copy()

        # Goal pixel and the radius the fruit should subtend there.
        cv2.drawMarker(vis, (int(u_star), int(v_star)), (0, 200, 255),
                       cv2.MARKER_CROSS, 14, 2)
        cv2.circle(vis, (int(u_star), int(v_star)), int(max(1, r_star)),
                   (0, 200, 255), 1)

        for t in self.tracker.tracks:
            is_target = (t.id == self.target_id)
            c = (0, 255, 0) if is_target else (160, 160, 160)
            u, v = int(t.uv[0]), int(t.uv[1])
            cv2.circle(vis, (u, v), int(max(2, t.r)), c, 2 if is_target else 1)
            cv2.drawMarker(vis, (u, v), c, cv2.MARKER_TILTED_CROSS, 8, 1)
            cv2.putText(vis, "T%d%s%s" % (t.id, "*" if is_target else "",
                                          " coast%d" % t.misses
                                          if t.misses else ""),
                        (u + 6, v - 6), cv2.FONT_HERSHEY_PLAIN, 0.8, c, 1,
                        cv2.LINE_AA)

        if sel is not None:
            cv2.rectangle(vis, (int(sel.u_min), int(sel.v_min)),
                          (int(sel.u_max), int(sel.v_max)), (0, 255, 0), 1)
        cv2.putText(vis, "lam_eff=%.2f (lam=%.2f) dt=%.3f |e|=%.1f tracks=%d"
                    % (self.last_lam_eff, self.lam, self.last_dt,
                       self.last_e_norm, len(self.tracker.tracks)),
                    (4, 12), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1,
                    cv2.LINE_AA)

        out = Image()
        out.header = m0.header
        out.height, out.width = m0.height, m0.width
        out.encoding = "rgb8"
        out.step = m0.width * 3
        out.data = vis.tobytes()
        self.dbg.publish(out)


def main(args=None):
    RT.init(args)
    node = IBVS()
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
