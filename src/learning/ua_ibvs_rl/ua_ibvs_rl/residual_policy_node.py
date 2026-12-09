#!/usr/bin/env python3
"""Run the base controller plus the learned residual, once per new frame.

    ros2 launch ua_ibvs_rl residual_servo.launch.py policy:=/path/to/policy_final.ts

WHY THIS NODE COMPUTES u_base ITSELF instead of listening to `ibvs_node` and
adding to it. Two reasons, and the second is the important one.

  1. There is no topic carrying `u_base`. `ibvs_node` publishes the integrated
     joint POSITION on /arm_controller/command, and recovering a velocity from
     it needs the same measured dt the node already has, plus the assumption
     that nothing else published in between.

  2. DESIGN.md's ablation rule: "switches sit on the arrows, not inside the
     boxes", so a flag flip swaps a whole edge and is the only difference
     between two runs. This node IS that edge. It imports the same control law
     from `ua_ibvs_rl.base_policy`, which imports the same math from
     `visual_servo_core.vs_common` that `ibvs_node` runs. With `~alpha:=0` it is
     the baseline arm, computed by the identical code path -- so a difference
     between arms cannot come from the harness. Run this node OR `ibvs_node`,
     never both: two publishers on /arm_controller/command is two controllers
     fighting.

WHAT IT REFUSES TO DO.

  * It will not run without a policy unless `~allow_base_only` is set. A
    residual node that silently degrades to the baseline is a run mislabelled
    in the results table.
  * It will not load a checkpoint whose observation layout differs from this
    code's (policy_io raises). A layout mismatch produces a plausible command
    from a scrambled observation and nothing else would catch it.
  * It takes K from `camera_info` and never from a literal (D-01). Under
    Gazebo Fortress the gz Sensors system publishes camera_info and
    ros_gz_bridge carries it; the detector still republishes the intrinsics it
    actually used, which is what this node reads. Without them, this node
    waits and says what it is waiting for. (Under Gazebo Classic no CameraInfo
    was published at all -- see docs/migration/ROS2_PORT.md M-12.)
  * It acts ONCE PER NEW FRAME on the MEASURED interval, never on a fixed
    rate. See DESIGN.md 6.1 for the run this rule comes from.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-09)
---------------------------------------------------
* rospy's `Rate(60)` loop became a 60 Hz timer on the executor. The POLL is
  kept deliberately: the node still acts only when the detection stamp
  CHANGES, so the "one measurement, five commands" failure of DESIGN.md 6.1
  cannot come back through a timer.
* `CameraInfo.K` -> `.k`.
* rospy let a String publisher take a bare str; rclpy requires the message, so
  every `pub_state.publish(...)` now wraps in `String(data=...)`.
* ResidualState moved to the ua_ibvs_rl_msgs package: rosidl cannot generate
  interfaces inside an ament_python package (M-02).
"""

import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile,
                       ReliabilityPolicy)
from rclpy.time import Time
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import Bool, Float64MultiArray, String

from ua_ibvs_rl import config as cfgmod

cfgmod.bootstrap_source_path()   # sibling workspace packages, source checkout

from ua_ibvs_rl import base_policy, features, policy_io, safety  # noqa: E402
from ua_ibvs_rl_msgs.msg import ResidualState  # noqa: E402
from potato_arm_msgs.msg import PotatoDetectionArray  # noqa: E402
from visual_servo_core import vs_common as V  # noqa: E402
from visual_servo_core import joint_spec  # noqa: E402
# THE SAME COMMAND PATH AS EVERY OTHER LAW, NOT A SECOND ONE. See the
# command-interface block in __init__ for what this node used to do instead.
from visual_servo_control import command_out  # noqa: E402


class ResidualPolicyNode(Node):

    def __init__(self):
        super().__init__("residual_policy_node")

        for name, default in (("config", ""), ("policy", ""),
                              ("policy_git_sha", "unknown"),
                              ("policy_config_sha", "")):
            self.declare_parameter(name, default)
        self.declare_parameter("allow_base_only", False)
        self.declare_parameter("start_enabled", False)
        self.declare_parameter("dry_run", False)
        # TRANSITION LOGGING (live-sim dataset collection).
        #
        # train_residual.py learns in the ANALYTIC environment, which is
        # self-contained and fast. It does not see Gazebo, so nothing in this
        # workspace previously turned a live run into SAC-compatible data.
        # This does, and it writes the SAME observation vector the trainer
        # loads -- features.build() with the same Normaliser and the same
        # LAYOUT -- so a checkpoint trained on analytic data and a transition
        # recorded here are in one space by construction, not by agreement.
        #
        # `policy_io` refuses a checkpoint whose layout differs from this
        # code's, and test_r5_observation_layout pins LAYOUT, so a silent
        # drift between the two sources cannot pass unnoticed.
        #
        # OFF BY DEFAULT: writing an .npz per episode on a machine whose
        # dominant cost is already the renderer should be opted into.
        self.declare_parameter("log_transitions", False)
        self.declare_parameter("transition_dir", "")

        cfg_path = self.get_parameter("config").value or None
        self.cfg, self.config_sha = cfgmod.load(cfg_path)
        self.git_sha = cfgmod.git_sha()

        self.base = base_policy.make_base_policy(self.cfg)
        self.projector = safety.Projector(self.cfg)
        self.norm = features.Normaliser(self.cfg, base_policy.limits())
        self._log_tr = bool(self.get_parameter("log_transitions").value)
        self._tr = {k: [] for k in ("obs", "act", "rew", "next_obs", "done")}
        self._pending = None
        self._tr_written = False
        self._reward_warned = False
        self._reward = None
        if self._log_tr:
            try:
                from ua_ibvs_rl.reward import Reward
                self._reward = Reward(self.cfg)
            except Exception as exc:                     # noqa: BLE001
                self.get_logger().warn(
                    "transition logging is on but Reward could not be built "
                    "(%s); rewards will be NaN and must be re-scored offline."
                    % exc)

        # alpha's default comes from the config file, so it is declared only
        # once the config is loaded.
        self.declare_parameter("alpha", float(self.cfg["residual"]["alpha_deploy"]))
        self.alpha = float(self.get_parameter("alpha").value)
        self.allow_base_only = bool(self.get_parameter("allow_base_only").value)
        self.enabled = bool(self.get_parameter("start_enabled").value)
        self.dry_run = bool(self.get_parameter("dry_run").value)
        self.fruit_r = float(self.cfg["base"]["ibvs"]["fruit_radius_m"])
        self.r_bias = float(self.cfg["base"]["ibvs"]["radius_bias_px"])
        self.latch_dist = float(self.cfg["limits"]["occlusion_latch_m"])
        self.miss_tolerance = int(self.cfg["observation"]["miss_tolerance"])

        # ---- policy
        self.policy = None
        self.checkpoint_sha = ""
        self.config_matches = False
        path = self.get_parameter("policy").value
        if path:
            self._load_policy(path)
        elif not self.allow_base_only:
            # NAME BOTH SPELLINGS. The parameter is `allow_base_only`, but
            # almost nobody reaches this node through `ros2 run` -- they use
            # launch/residual_servo.launch.py, where the SAME switch is spelled
            # `base_only`. A message that names only the parameter sends a
            # launch-file user to `-p allow_base_only:=true`, which `ros2
            # launch` does not accept, so the refusal reads as a broken node
            # rather than as the deliberate gate it is. Measured 2026-08-23: a
            # bare `ros2 launch ua_ibvs_rl residual_servo.launch.py` produced
            # exactly that confusion.
            self.get_logger().fatal(
                "residual_policy_node: no `policy` given and "
                "`allow_base_only` is false. Refusing to start: a residual "
                "node that quietly runs the baseline puts a mislabelled row "
                "in the results table.\n"
                "  via ros2 launch:  ros2 launch ua_ibvs_rl "
                "residual_servo.launch.py base_only:=true\n"
                "                    ros2 launch ua_ibvs_rl "
                "residual_servo.launch.py policy:=/path/to/policy_final.ts\n"
                "  via ros2 run:     ros2 run ua_ibvs_rl residual_policy_node "
                "--ros-args -p allow_base_only:=true\n"
                "                    ros2 run ua_ibvs_rl residual_policy_node "
                "--ros-args -p policy:=/path/to/policy_final.ts\n"
                "`base_only` runs the A0 arm deliberately (alpha forced to 0). "
                "Train a policy first with: ros2 run ua_ibvs_rl train_residual")
            raise SystemExit(2)
        else:
            self.get_logger().warn(
                "residual_policy_node: running BASE ONLY (alpha forced to 0) "
                "because allow_base_only is true and no policy was given.")
            self.alpha = 0.0

        # ---- state
        self.K = None
        self.q = None
        self.last_stamp = None
        self.u_prev = np.zeros(5)
        self.n_missed = 0
        self.last_s = None
        self.last_Z = None
        self.fsm = "SEARCH"
        self.latched = False
        self.step = 0
        self.det = None
        self.det_stamp = None

        # THE COMMAND INTERFACE IS EXPLICIT AND CHECKED, exactly as it is for
        # ibvs_node, pbvs_node, hybrid_node, home_pose_node and the sequencer.
        #
        # THIS NODE WAS NEVER PORTED, AND IT WAS BROKEN TWO WAYS AT ONCE. It
        # published `q_new` -- an integrated POSITION setpoint -- straight onto
        # a raw publisher on `/arm_controller/command`:
        #
        #   1. WRONG TOPIC. That is the ROS 1 name, singular. The benchmark
        #      loads velocity_controllers/JointGroupVelocityController on
        #      `/arm_velocity_controller/commands`, PLURAL. The ROS 1 name is
        #      silently ignored and presents as "the arm did not move"
        #      (the development notes).
        #   2. WRONG UNITS. Had the topic been right, it would have handed a
        #      position like 2.73 to a controller that reads rad/s -- roughly
        #      7x the arm's 0.4 rad/s ceiling, on the first frame the law acts.
        #      That is precisely the hazard command_out exists to prevent
        #      (ROS2_PORT.md M-23), and it is why this is routed through
        #      CommandPublisher rather than given a corrected topic name.
        #
        # Defaults match servo.launch.py so the residual arm and the analytic
        # arm cannot disagree about where commands go or in what units.
        self.declare_parameter("command_topic",
                               "/arm_velocity_controller/commands")
        self.declare_parameter("command_interface", command_out.VELOCITY)
        self.cmd = command_out.CommandPublisher(
            self, self.get_parameter("command_topic").value,
            self.get_parameter("command_interface").value)
        ok, detail = self.cmd.verify_against_controller_manager()
        if not ok:
            raise RuntimeError(
                "command interface refused: %s. Publishing the wrong units "
                "here commands rad/s where radians were meant." % detail)
        self.get_logger().info(
            "command interface: %s -> %s (%s)"
            % (self.get_parameter("command_interface").value,
               self.get_parameter("command_topic").value, detail))
        self.pub_res = self.create_publisher(
            ResidualState, "~/residual_state", 10)
        self.pub_state = self.create_publisher(String, "~/state", 1)

        # TWO SUBSCRIPTIONS ON ONE TOPIC, exactly as ibvs_node does, and for
        # the same reason. `tomato_detector` publishes ~/camera_info_used with
        # TRANSIENT_LOCAL durability and writes it ONCE, so a VOLATILE
        # subscriber that connects afterwards never receives it and waits
        # forever. MEASURED 2026-08-23 against a live sim: the detector was
        # tracking 6 fruit at 85% acceptance and publishing valid intrinsics
        # (fx=350.107), while this node sat in "waiting for camera_info on
        # /tomato_detector/camera_info_used" for 562 consecutive state
        # messages and the arm never moved.
        #
        # The volatile one carries live updates from any publisher; the
        # transient-local one retrieves the retained sample from a latched one.
        # _on_info only assigns K, so receiving the same message twice is
        # harmless.
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info, 1)
        self.create_subscription(
            CameraInfo, "~/camera_info", self._on_info,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(PotatoDetectionArray, "~/detections",
                                 self._on_det, 1)
        # D-16 Option B phase 2: the arm's vocabulary, resolved once.
        self.joint_names = self._resolve_joints()

        self.create_subscription(JointState, "/joint_states", self._on_js, 1)
        self.create_subscription(Bool, "~/enable", self._on_enable, 1)

        # Poll for a NEW frame rather than act on the timer itself: acting once
        # per frame on the measured interval is the fix for the failure in
        # DESIGN.md 6.1, where one measurement drove five commands.
        self.create_timer(1.0 / 60.0, self._tick)

        self.get_logger().info(
            "residual_policy_node up. base=%s alpha=%.3f policy=%s "
            "config_sha=%s git=%s obs_dim=%d dry_run=%s"
            % (self.base.kind, self.alpha, path or "(none)",
               self.config_sha[:12], self.git_sha, features.observation_dim(),
               self.dry_run))

    # ------------------------------------------------------------- policy
    def _load_policy(self, path):
        import torch
        if path.endswith(".ts"):
            # TorchScript: the deterministic actor only, exported and verified
            # against the eager module at export time.
            self.policy = torch.jit.load(path, map_location="cpu").eval()
            self.checkpoint_sha = self.get_parameter("policy_git_sha").value
            self.config_matches = bool(
                self.get_parameter("policy_config_sha").value == self.config_sha)
            self.get_logger().info("loaded TorchScript policy %s" % path)
        else:
            payload = policy_io.load(path)
            self.checkpoint_sha = payload.get("git_sha", "unknown")
            self.config_matches = policy_io.check_config_match(
                payload, self.config_sha, log=self.get_logger().warn)
            agent = policy_io.build_agent(payload, self.cfg)
            self._agent = agent
            self.policy = None            # eager path uses self._agent.act
            self.get_logger().info(
                "loaded checkpoint %s (trained at git %s)"
                % (path, self.checkpoint_sha))

    def _step_reward(self, base_cmd, a_clip, u_total, u_prev, s_meas):
        """Scalar reward for one live step.

        USES THE SAME Reward CLASS THE ANALYTIC TRAINER USES, so a transition
        recorded here is scored on the same scale as one generated offline.
        If it cannot be constructed -- an older config, a missing term -- the
        reward is written as NaN rather than as 0.0, because a zero reward is
        a real value in this scale and an unscored step is not.
        """
        if self._reward is None:
            return float("nan")
        try:
            # POSITIONAL ORDER MATTERS AND IS EASY TO GET WRONG:
            # Reward.__call__(base_cmd, a_applied, u_total, u_prev, s_meas, K,
            #                 succeeded=False, failed=False, gt_jaw_error_m)
            # An earlier version of this call passed the safety report and the
            # FSM string into `succeeded`/`failed`, which would have scored
            # every step as a truthy success. Keywords now, so a signature
            # change fails loudly instead of shifting silently.
            info = self._reward(base_cmd, a_clip, u_total, u_prev,
                                s_meas, self.K,
                                succeeded=False,
                                failed=(self.fsm == "HALT"))
            return float(getattr(info, "total", float("nan")))
        except Exception:                                # noqa: BLE001
            # Logged once, not per frame: a reward that cannot be computed is
            # a property of the config, not of this step.
            if not self._reward_warned:
                self._reward_warned = True
                self.get_logger().warn(
                    "reward could not be computed for live transitions; "
                    "writing NaN. The observations and actions are still "
                    "valid -- re-score offline with ua_ibvs_rl.reward.")
            return float("nan")

    def write_transitions(self):
        """Flush the episode to an .npz. Idempotent; safe at shutdown."""
        if not self._log_tr or self._tr_written:
            return
        n = len(self._tr["obs"])
        if n == 0:
            self.get_logger().warn(
                "log_transitions was on but 0 transitions were collected: the "
                "control loop never completed two consecutive frames. Nothing "
                "written.")
            self._tr_written = True
            return
        import datetime
        d = self.get_parameter("transition_dir").value or os.path.join(
            os.path.expanduser("~"), "potato_arm_runs", "transitions")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "transitions_%s.npz"
                            % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        np.savez_compressed(
            path,
            obs=np.asarray(self._tr["obs"], np.float32),
            act=np.asarray(self._tr["act"], np.float32),
            rew=np.asarray(self._tr["rew"], np.float32),
            next_obs=np.asarray(self._tr["next_obs"], np.float32),
            done=np.asarray(self._tr["done"], np.float32),
            # PROVENANCE TRAVELS WITH THE DATA. A buffer whose layout or
            # config differs from the trainer's is unusable, and the only way
            # to find out later is if it says so here.
            obs_dim=np.int32(features.observation_dim()),
            layout=np.array([n for n, _d, _c in features.LAYOUT]),
            config_sha=np.array(self.config_sha),
            git_sha=np.array(self.git_sha),
            alpha=np.float32(self.alpha))
        self._tr_written = True
        nan = int(np.isnan(np.asarray(self._tr["rew"], float)).sum())
        self.get_logger().info(
            "wrote %d transitions to %s (obs_dim=%d, %d unscored rewards)"
            % (n, path, features.observation_dim(), nan))

    def _act(self, obs):
        """(a, inference_seconds). Deterministic, always."""
        t0 = time.perf_counter()
        if self.policy is not None:
            import torch
            with torch.no_grad():
                x = torch.as_tensor(obs.reshape(1, -1))
                a = self.policy(x).numpy()[0]
        elif getattr(self, "_agent", None) is not None:
            a = self._agent.act(obs, deterministic=True)
        else:
            a = np.zeros(5)
        return np.asarray(a, float).reshape(5), time.perf_counter() - t0

    # ----------------------------------------------------------- callbacks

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
        # ROS 2 spells this field `k`.
        self.K = np.array(m.k, dtype=float).reshape(3, 3)

    def _on_js(self, m):
        idx = {}
        for i, n in enumerate(m.name):
            idx[n] = i
        try:
            self.q = np.array([m.position[idx[n]] for n in self.joint_names],
                              dtype=float)
        except KeyError:
            pass

    def _on_enable(self, m):
        self.enabled = bool(m.data)
        self.get_logger().info(
            "residual_policy_node: enabled=%s" % self.enabled)

    def _on_det(self, m):
        self.det = m
        self.det_stamp = m.header.stamp

    # ---------------------------------------------------------------- loop
    def _tick(self):
        """60 Hz poll. Acts only when the DETECTION STAMP has changed."""
        if not self._ready():
            return
        stamp = self.det_stamp
        if self.last_stamp is not None and stamp == self.last_stamp:
            return
        dt_raw = ((Time.from_msg(stamp)
                   - Time.from_msg(self.last_stamp)).nanoseconds * 1e-9
                  if self.last_stamp is not None else 1.0 / 6.07)
        self.last_stamp = stamp
        self._frame(dt_raw)

    def _ready(self):
        if self.K is None:
            self.pub_state.publish(String(
                data="waiting for camera_info on "
                     + self.resolve_topic_name("~/camera_info")
                     + ". The detector republishes the intrinsics it used on "
                       "its camera_info_used topic; remap this there."))
            return False
        if self.q is None:
            self.pub_state.publish(String(data="waiting for /joint_states"))
            return False
        if self.det_stamp is None:
            self.pub_state.publish(String(
                data="waiting for detections on "
                     + self.resolve_topic_name("~/detections")))
            return False
        if not self.enabled:
            self.pub_state.publish(String(
                data="disabled (publish true on "
                     + self.resolve_topic_name("~/enable") + ")"))
            return False
        return True

    def _select(self):
        """Nearest detection to the GOAL pixel, not to the principal point.

        DESIGN.md 3.2, measured: picking by principal point chose a fruit
        47 px from cx while the centre fruit sat 2.4 px from the goal, then
        dragged it 113 px across the frame, knocked the other fruit off the
        plant, lost association and diverged (Z 0.25 -> 1.27 m,
        cond(L J) 172 -> 3400).
        """
        s_star, _p, ok, _why = self.base.goal_features(self.q, self.K)
        if not ok or self.det is None or not self.det.detections:
            return None
        best = None
        best_d = None
        for d in self.det.detections:
            dd = ((d.u_center - s_star[0]) ** 2 + (d.v_center - s_star[1]) ** 2)
            if best_d is None or dd < best_d:
                best, best_d = d, dd
        return best

    def _frame(self, dt_raw):
        dt = self.projector.clamp_dt(dt_raw)
        d = self._select()

        msg = ResidualState()
        msg.header.stamp = self.last_stamp
        msg.header.frame_id = "camera_left_optical_frame"
        msg.policy_loaded = bool(self.policy is not None
                                 or getattr(self, "_agent", None) is not None)
        msg.checkpoint_sha = self.checkpoint_sha
        msg.config_sha256 = self.config_sha
        msg.base_kind = self.base.kind
        msg.dt = dt

        if d is None:
            self.n_missed += 1
            self.fsm = "PREDICT" if self.last_s is not None else "SEARCH"
            msg.reason = ("no detection: coasting, miss %d/%d, fsm=%s"
                          % (self.n_missed, self.miss_tolerance, self.fsm))
            msg.zeroed_fsm = True
            self.pub_res.publish(msg)
            self.pub_state.publish(String(data=msg.reason))
            return

        self.n_missed = 0
        r_px = 0.25 * ((d.u_max - d.u_min) + (d.v_max - d.v_min))
        r_px = max(r_px + self.r_bias, 1.0)
        s_meas = np.array([d.u_center, d.v_center, r_px], dtype=float)
        Z = V.estimate_depth_from_radius(r_px, self.K, self.fruit_r)

        # The gripper occludes the fruit from below on the last few
        # centimetres; the blob is clipped, its area drops, and Z = fx*R/r
        # reads FURTHER AWAY exactly when the arm should be stopping. Past the
        # latch the approach completes open loop from a pose measured while
        # the view was still clean.
        if not self.latched and Z < self.latch_dist:
            self.latched = True
            self.get_logger().info(
                "OCCLUSION LATCH at Z=%.3f m < %.3f m - holding"
                % (Z, self.latch_dist))
        if self.latched:
            msg.reason = ("LATCHED (Z=%.3f < %.3f) holding last pose"
                          % (Z, self.latch_dist))
            msg.zeroed_fsm = True
            self.pub_res.publish(msg)
            self.pub_state.publish(String(data=msg.reason))
            return

        self.fsm = "SERVO"
        base_cmd = self.base.compute(self.q, s_meas, Z, dt, self.K)

        # Confidence: the uncertainty estimator of Phase 1 is what will fill
        # these. Until it exists the detector score is the only real one, and
        # the rest are declared unavailable rather than invented -- a policy
        # reading a fabricated confidence would be reading noise with a
        # confident name.
        conf = (float(d.confidence), float(d.confidence), 0.0, 0.0)

        obs = features.build(
            self.norm, base_cmd, s_meas, Z, 0.0, conf, self.q, self.u_prev,
            dt, self.fsm, base_cmd.p_star_cam, False, self.n_missed, self.step)

        a, inf_s = self._act(obs)
        u_total, q_new, u_res, a_clip, rep = self.projector.project(
            self.q, base_cmd, a, self.alpha, dt, self.fsm)

        if not self.dry_run:
            # CommandPublisher converts the SAME clamped q_new to whichever
            # units the live controller wants; it is one decision, two
            # encodings. dt is the MEASURED frame interval, taken from the
            # detection stamps, so the velocity form is correct in sim time
            # whatever the real-time factor is.
            self.cmd.publish(self.q, q_new, dt)

        # ---- transition logging -------------------------------------
        # (obs_t, a_t, r_t, obs_{t+1}, done_t) is only complete once the NEXT
        # observation exists, so each step closes the PREVIOUS transition
        # rather than inventing a next_obs for the current one. The last step
        # of an episode is closed at shutdown, with done taken from the FSM.
        if self._log_tr:
            if self._pending is not None:
                p_obs, p_act, p_rew = self._pending
                self._tr["obs"].append(p_obs)
                self._tr["act"].append(p_act)
                self._tr["rew"].append(p_rew)
                self._tr["next_obs"].append(obs)
                # DONE IS A GENUINE TERMINAL, NOT A TIMEOUT. train_residual's
                # header is explicit that running out of episode clock is not
                # evidence the state was worthless, and marking it terminal
                # teaches the critic that slow is as bad as lost. HALT is the
                # only terminal this node can observe.
                self._tr["done"].append(
                    1.0 if self.fsm == "HALT" else 0.0)
            self._pending = (obs, np.asarray(a_clip, np.float32),
                             float(self._step_reward(base_cmd, a_clip,
                                                     u_total, self.u_prev,
                                                     s_meas)))

        self.u_prev = u_total
        self.step += 1

        msg.alpha = self.alpha
        msg.u_base = list(np.asarray(base_cmd.u, float))
        msg.a_raw = list(a_clip)
        msg.u_residual = list(u_res)
        msg.u_total = list(u_total)
        msg.clamped_rate = rep.clamped_rate
        msg.clamp_rate_worst = rep.clamp_rate_worst
        msg.clamp_rate_limit = rep.clamp_rate_limit
        msg.clamped_limit = rep.clamped_limit
        msg.refused_collision = rep.refused_collision
        msg.zeroed_fsm = rep.zeroed_fsm
        msg.zeroed_singular = rep.zeroed_singular
        msg.sigma_min = rep.sigma_min
        msg.sigma_threshold = rep.sigma_threshold
        msg.inference_s = inf_s
        msg.reason = rep.reason if rep.any_clamp else base_cmd.reason
        self.pub_res.publish(msg)

        if rep.any_clamp:
            self.get_logger().info("residual: %s" % msg.reason,
                                   throttle_duration_sec=1.0)
        self.pub_state.publish(String(data=
            "e=(%+.1f,%+.1f,%+.1f)px Z=%.3f sigma_min=%.2f lam_eff=%.2f "
            "|u_res|=%.4f dt=%.3f %s"
            % (base_cmd.e[0], base_cmd.e[1], base_cmd.e[2], Z,
               base_cmd.sigma_min, base_cmd.lambda_effective,
               float(np.linalg.norm(u_res)), dt, msg.reason)))


def main(args=None):
    RT.init(args)
    node = ResidualPolicyNode()
    try:
        RT.spin(node)
    finally:
        # Flush the episode BEFORE the node is destroyed: write_transitions
        # reads node parameters and the logger.
        try:
            node.write_transitions()
        except Exception as exc:                         # noqa: BLE001
            print("transition flush failed: %s" % exc, file=sys.stderr)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
