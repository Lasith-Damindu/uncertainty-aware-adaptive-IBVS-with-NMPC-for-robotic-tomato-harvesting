"""ROS/motion methods of Sequencer's existing worker-thread state machine.

There is no second node or command loop. The worker exclusively calls these
methods before grasp and after verified release. Callbacks only queue inputs.
"""
import json
from collections import Counter, deque

import numpy as np
import rclpy
from controller_manager_msgs.srv import ListControllers
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, String
from potato_arm_msgs.msg import PotatoDetectionArray

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import joint_spec
from visual_servo_core import vs_common as V
from .active_perception import Policy, configuration, defaults, pattern
from .perception_frames import FrameInbox, sensors_fresh
from .search_motion import CollisionGuard, SearchPlanner

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class ActiveSearchRuntime:
    def _init_active_perception(self):
        values = {name: self.declare_parameter(name, value).value
                  for name, value in defaults().items()}
        self.search_config = configuration(values)
        self.target_source = getattr(self, "target_source", "detector")
        if not np.isfinite(self.rate_hz) or self.rate_hz <= 0:
            raise ValueError("rate must be finite and positive")
        if self.harvest_all and not self.place_enabled:
            raise ValueError("harvest_all requires place_enabled: never search while holding a fruit")
        self._search_transition_counts = Counter()
        self.ap = Policy(self.search_config, self._ap_transition)
        self.inbox = FrameInbox()
        self._latest_meta = self._latest_array = None
        self._camera_k = None
        self._home_ready = False
        self._fruit_field_ready = False
        self._breaking_enabled = False
        self._servo_ack = None
        self._servo_owned = False
        self._robot_xml = None
        self._health_at = -float("inf")
        self._controller_ok = False
        self._health_future = None
        self._health_sent_at = -float("inf")
        self._completed_xyz = []
        self._planner = None
        self._observation_q = None
        self._last_target_xyz = None
        self._last_target_uv = None
        self._pregrasp_gap = None
        self._search_reference = None
        self._reference_mode = None
        self._last_debug = -float("inf")
        self._oracle_batches = deque(maxlen=self.inbox.capacity)
        radius_min = self.declare_parameter("oracle_radius_min_mm", 0.0).value
        radius_max = self.declare_parameter("oracle_radius_max_mm", 0.0).value
        self._oracle_radius_bounds = (radius_min, radius_max)
        self.pub_locked = self.create_publisher(PotatoDetectionArray, "~/target_detections", 1)
        self.pub_search_metrics = self.create_publisher(String, "~/metrics_json", 1)
        if self.target_source == "oracle":
            if not 0 < radius_min <= radius_max:
                raise ValueError("oracle requires the launch's detector radius bounds")
            self.create_subscription(String, "/fruit_ground_truth/oracle_targets",
                                     self._on_oracle, 10, callback_group=self._grp)
        else:
            self.create_subscription(PotatoDetectionArray, "/tomato_detector/detections",
                                     lambda msg: self.inbox.add(message=msg), 10, callback_group=self._grp)
            self.create_subscription(String, "/tomato_detector/metrics_json",
                                     self._on_detector_metrics, 10, callback_group=self._grp)
        self.create_subscription(CameraInfo, "/tomato_detector/camera_info_used",
                                 self._on_search_camera, LATCHED, callback_group=self._grp)
        self.create_subscription(Bool, "/home_pose/ready",
                                 lambda msg: setattr(self, "_home_ready", msg.data),
                                 LATCHED, callback_group=self._grp)
        self.create_subscription(Bool, "/fruit_field/ready",
                                 lambda msg: setattr(self, "_fruit_field_ready", msg.data),
                                 LATCHED, callback_group=self._grp)
        self.create_subscription(Bool, "/abscission_node_enhanced/breaking_enabled",
                                 lambda msg: setattr(self, "_breaking_enabled", msg.data),
                                 LATCHED, callback_group=self._grp)
        self.create_subscription(Bool, "/%s_node/enabled" % self.method,
                                 lambda msg: setattr(self, "_servo_ack", msg.data),
                                 LATCHED, callback_group=self._grp)
        self.create_subscription(String, "/robot_description",
                                 lambda msg: setattr(self, "_robot_xml", msg.data),
                                 LATCHED, callback_group=self._grp)
        self._health_cli = self.create_client(ListControllers, "/controller_manager/list_controllers",
                                              callback_group=self._grp)
        self.create_timer(0.5, self._poll_search_health, callback_group=self._grp)

    def _on_oracle(self, msg):
        """Queue complete snapshots without replacing a fruit with its neighbour."""
        try:
            batch = json.loads(msg.data)
            if batch.get("schema_version") != 1 or not batch.get("fruit"):
                raise ValueError("missing oracle schema/fruit snapshot")
            with self.inbox.lock:
                self._oracle_batches.append(batch)
        except (ValueError, TypeError, AttributeError) as exc:
            self.get_logger().error("invalid oracle snapshot: %s" % exc,
                                    throttle_duration_sec=5.)

    def _on_search_camera(self, msg):
        self._camera_k = np.array(msg.k).reshape(3, 3)

    def _on_detector_metrics(self, msg):
        try:
            self.inbox.add(metrics=json.loads(msg.data))
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error("invalid detector status: %s" % exc, throttle_duration_sec=5.)

    def _poll_search_health(self):
        if self._health_future is not None:
            if not self._health_future.done():
                elapsed = self._now() - self._health_sent_at
                budget = self.search_config.search_controller_max_age_s
                if elapsed < budget:
                    return
                # ListControllers is read-only: a lost startup reply must not
                # leave readiness waiting on the same future for the whole run.
                self._health_cli.remove_pending_request(self._health_future)
                self._health_future.cancel()
                self._controller_ok = False
                self.get_logger().warn(
                    "controller health reply age %.3f >= %.3f s (sim); retrying read-only query"
                    % (elapsed, budget))
            else:
                try:
                    response = self._health_future.result()
                    # The controller this node's joints were resolved from
                    # (joint_spec), NOT a name guessed from the command topic:
                    # behind arm_cmd_arbiter the topic is /arm_cmd/sequencer
                    # and the guess ("arm_cmd") matched no controller, so the
                    # startup gate never opened (readiness T1.4 regression,
                    # MEASURED 2026-10-29).
                    name = joint_spec.DEFAULT_ARM_CONTROLLER
                    self._controller_ok = any(c.name == name and c.state == "active" and
                                               ((self.cmd.interface == "velocity" and "velocity_controllers/" in c.type)
                                                or (self.cmd.interface == "position" and "position_controllers/" in c.type))
                                               for c in response.controller)
                    self._health_at = self._now()
                except Exception as exc:
                    self._controller_ok = False
                    self.get_logger().error("controller health: %s" % exc, throttle_duration_sec=5.)
            self._health_future = None
        if self._health_cli.service_is_ready():
            self._health_sent_at = self._now()
            self._health_future = self._health_cli.call_async(ListControllers.Request())

    def _ap_transition(self, old, new, reason):
        self._search_transition_counts[new] += 1
        if old in self.ap.SEARCH and new in ("select_target", "approach"):
            self._search_transition_counts["search_acquisitions"] += 1
        self._set_stage(new, "%s -> %s: %s" % (old.upper(), new.upper(), reason))

    def _search_health(self, sensors=True):
        now, c = self._now(), self.search_config
        if c.search_require_fruit_field_ready and not self._fruit_field_ready:
            return False, "fruit initialization incomplete or unsafe removal failure"
        # v6 step 1 (user decision 2026-10-28): with a fruit field, no approach
        # before the plant is static and its pedicels can break; a pull made
        # earlier cannot detach anything (plantfix pp_after: breaking was
        # enabled at sim 44.1 s, during pick 1's detach). false restores the
        # old start.
        if (c.search_require_fruit_field_ready and c.search_require_breaking_enabled
                and not self._breaking_enabled):
            return False, ("plant not static / pedicel breaking not enabled yet "
                           "(/abscission_node_enhanced/breaking_enabled false)")
        if self.q is None or not 0 <= now-self._joint_stamp <= c.search_joint_max_age_s:
            return False, "stale joint states"
        if not self._controller_ok or not 0 <= now-self._health_at <= c.search_controller_max_age_s:
            return False, "controller health unavailable/inactive/stale"
        if sensors:
            if self._latest_meta is None:
                return False, "no source-stamped detector status"
            return sensors_fresh(self._latest_meta, now, c)
        return True, "ok"

    def _servo_switch(self, enabled):
        # Acknowledgement arrives only after the servo has processed the enable
        # callback (and sent zero on disable). No search command races a timer
        # that has not yet received the disable message.
        self._servo_ack = None
        self._enable(enabled)
        start = self._now()
        while rclpy.ok() and self._now()-start < self.search_config.search_observation_timeout_s:
            if self._servo_ack is enabled:
                self._servo_owned = enabled
                return True
            self._sleep(0.02)
        self._servo_owned = False
        self._zero_arm()
        self.ap.go("recovery", "servo ownership acknowledgement timed out")
        return False

    def _zero_arm(self):
        # Claim the arm first: with arm_cmd_arbiter, a zero from a node that
        # does not own the arm is dropped (the arbiter also zeroes on switch).
        sel = getattr(self, "pub_arm_select", None)
        if sel is not None:
            sel.publish(String(data="sequencer"))
        if self.q is not None:
            q = np.asarray(self.q).copy()
            self.cmd.publish(q, q, 1/self.rate_hz)

    def _active_startup(self):
        c = self.search_config
        start = self._now()
        # Do NOT send even a zero while home_pose owns the command topic.
        while rclpy.ok() and self._now()-start < c.search_startup_timeout_s:
            self._update_perception()
            healthy, why = self._search_health(sensors=False)
            if healthy and (self._home_ready or not c.search_require_home_ready) and self._robot_xml:
                break
            self._sleep(0.05)
        else:
            self.ap.go("recovery", "startup timeout after %.0f s (sim): require home-ready, live "
                       "joints/controller, URDF; last health check: %s"
                       % (c.search_startup_timeout_s, why))
            return False
        if self.joint_names != list(V.JOINT_ORDER):
            self.ap.go("recovery", "search IK supports potato_arm joint order only")
            return False
        if not self._servo_switch(False):
            return False
        if not self._settle_search():
            self.ap.go("recovery", "initial observation did not settle")
            return False
        self._observation_q = np.array(self.q, copy=True)
        self._pregrasp_gap = self._servo_param("pregrasp_jaw_dist_m", 0.065)
        try:
            guard = CollisionGuard(self._robot_xml, c.search_scene_sdf, c.search_scene_mesh_root,
                                   self.base_off, self.joint_names, self.grip_open, c)
            self._planner = SearchPlanner(c, self.gripper_len, self.rate_hz, guard)
        except Exception as exc:
            # Perception/servo can still find an immediately accepted target;
            # every search candidate is skipped with the unavailable-check reason.
            self._planner_error = str(exc)
            self.get_logger().error("search planner unavailable: %s" % exc)
        return True

    def _choose_accepted(self, targets):
        # Keep the established policy: IBVS/hybrid nearest projected goal;
        # PBVS nearest jaw. Tie-breaking by detector ID makes it reproducible.
        if self.q is None:
            return None
        jaw = K.jaw_position(self.q, self.gripper_len)
        if self.method != "pbvs":
            if self._camera_k is None:
                return None
            R, cam = V.camera_pose(self.q)
            p = R.T @ (jaw + self._pregrasp_gap*K.tool_axis(self.q)-cam)
            if p[2] <= 0:
                return None
            uv = (self._camera_k @ p)[:2]/p[2]
        ranked = []
        for tid, target in targets.items():
            d = target["detection"]
            xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                            self._get_detection_attr(d, 'table_y_m'),
                            self._get_detection_attr(d, 'table_z_m')])
            if self._get_detection_attr(d, 'table_frame_valid', False) and any(np.linalg.norm(xyz-old) < self.search_config.completed_target_exclusion_m
                                           for old in self._completed_xyz):
                continue
            if self.method == "pbvs":
                if not self._get_detection_attr(d, 'table_frame_valid', False) or not np.all(np.isfinite(xyz)):
                    continue
                cost = np.sum((xyz-jaw)**2)
            else:
                cost = np.sum((np.array([self._get_detection_attr(d, 'u_center'), self._get_detection_attr(d, 'v_center')])-uv)**2)
            if np.isfinite(cost):
                ranked.append((cost, tid))
        return min(ranked)[1] if ranked else None

    def _verify_locked(self, target):
        d, meta = target["detection"], target["metrics"]
        ok, _ = sensors_fresh(meta, self._now(), self.search_config, after=self.ap.barrier)
        if not ok or not self._get_detection_attr(d, 'table_frame_valid', False):
            return False
        xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                        self._get_detection_attr(d, 'table_y_m'),
                        self._get_detection_attr(d, 'table_z_m')])
        expected = K.jaw_position(self.q, self.gripper_len) + self._pregrasp_gap*K.tool_axis(self.q)
        c = self.search_config
        radius = next((t["r_obs_mm"] for t in meta["tracks"] if t["id"] == self.ap.locked), None)
        return bool(np.all(np.isfinite(xyz)) and
                    np.all(xyz >= c.search_workspace_min_m) and np.all(xyz <= c.search_workspace_max_m) and
                    radius is not None and np.isfinite(radius) and
                    meta["r_obs_min_mm"] <= radius <= meta["r_obs_max_mm"] and
                    np.linalg.norm(xyz-expected) <= c.final_verify_position_tolerance_m)

    def _get_detection_attr(self, d, attr, default=None):
        """Get attribute from detection (works for both object and dict)."""
        if hasattr(d, attr):
            return getattr(d, attr)
        elif isinstance(d, dict):
            return d.get(attr, default)
        return default

    def _rebind_locked(self, frame):
        """D-72: keep the locked target when the detector restarts its track.

        MEASURED 2026-11-02: at a static standoff pose the detector retired the
        target's track ("coasted 12 > max_misses 6") and re-created the same
        fruit as a new id with identical R_obs/Z within a frame, so the
        sequencer's 'target unseen for 3 s' fired on a fruit in plain view. When
        the locked id is absent from a frame, the nearest detection is adopted
        if it lies within view_reacquire_gate_m of the target's last 3D point
        (both points valid) or, without 3D, within one target radius in the
        image of its last pixel. target_rebind False = off.
        """
        if not getattr(self, "target_rebind", False) or self.ap.locked is None:
            return
        if not frame.targets or self.ap.locked in frame.targets:
            return
        gate_m = float(getattr(self, "view_reacquire_gate_m", 0.03))
        best = None
        for tid, target in frame.targets.items():
            d = target["detection"]
            xyz = np.array([self._get_detection_attr(d, k)
                            for k in ('table_x_m', 'table_y_m', 'table_z_m')], float)
            if (self._last_target_xyz is not None
                    and self._get_detection_attr(d, 'table_frame_valid', False)
                    and np.all(np.isfinite(xyz))):
                dist = float(np.linalg.norm(xyz - self._last_target_xyz))
                if dist <= gate_m and (best is None or dist < best[1]):
                    best = (tid, dist, "3D %.4f m <= %.3f m" % (dist, gate_m))
            elif getattr(self, "_last_target_uv", None) is not None:
                u0, v0, r0 = self._last_target_uv
                dpx = float(np.hypot(self._get_detection_attr(d, 'u_center') - u0,
                                     self._get_detection_attr(d, 'v_center') - v0))
                if dpx <= max(r0, 1.0) and (best is None or best[2].startswith("px")):
                    if best is None or dpx < best[1]:
                        best = (tid, dpx, "px %.1f <= target radius %.1f" % (dpx, r0))
        if best is None:
            return
        old = self.ap.locked
        self.ap.locked = best[0]
        self.ap.locked_seen = frame.stamp
        if getattr(self, "_current_target", None) == old:
            self._current_target = best[0]
        self.get_logger().info("target %s re-bound to track %s (%s): the detector "
                               "restarted the track of the same fruit"
                               % (old, best[0], best[2]))

    def _observe_frame(self, frame):
        """Every drained frame, unfiltered, before eligibility: a worker that
        must see each detection (not only the latest frame) overrides this."""

    def _update_perception(self):
        rows = self.inbox.drain()
        if getattr(self, "target_source", "detector") == "oracle" and self.q is not None and self._camera_k is not None:
            from .oracle_perception import oracle_frame
            with self.inbox.lock:
                batches = list(self._oracle_batches)
                self._oracle_batches.clear()
            for batch in batches:
                rows.append(oracle_frame(batch, np.array(self.q, copy=True),
                                         self._joint_stamp, self._camera_k,
                                         self._oracle_radius_bounds))
        for frame, msg, meta in sorted(rows, key=lambda row: row[0].stamp):
            if self._latest_meta is None or meta.get("stamp_ns", 0) > self._latest_meta.get("stamp_ns", 0):
                self._latest_meta, self._latest_array = meta, msg
            self._observe_frame(frame)
            eligible = {}
            for tid, target in frame.targets.items():
                d = target["detection"]
                xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                                self._get_detection_attr(d, 'table_y_m'),
                                self._get_detection_attr(d, 'table_z_m')])
                table_frame_valid = self._get_detection_attr(d, 'table_frame_valid', False)
                valid_3d = table_frame_valid and np.all(np.isfinite(xyz)) and sensors_fresh(meta, self._now(), self.search_config)[0]
                if self.method == "pbvs" and not valid_3d:
                    continue
                if valid_3d and any(np.linalg.norm(xyz-old) < self.search_config.completed_target_exclusion_m
                                    for old in self._completed_xyz):
                    continue
                eligible[tid] = target
            frame.targets = eligible
            self._rebind_locked(frame)
            # Post-motion frames require depth AND TF from after the barrier.
            # IBVS still receives accepted 2D detections with missing depth
            # during approach. Final verification separately demands valid 3D.
            if self.ap.state in self.ap.SEARCH and self.ap.observing:
                ok, _ = sensors_fresh(meta, self._now(), self.search_config, self.ap.barrier)
                if not ok:
                    continue
            if not self.ap.feed(frame, self._now(), self._choose_accepted, self._verify_locked):
                continue
            selected = PotatoDetectionArray()
            selected.header = msg.header
            target = frame.targets.get(self.ap.locked)
            if target is not None:
                d = target["detection"]
                self._last_target_uv = (float(self._get_detection_attr(d, 'u_center')),
                                        float(self._get_detection_attr(d, 'v_center')),
                                        0.5 * float(self._get_detection_attr(d, 'u_max')
                                                    - self._get_detection_attr(d, 'u_min')))
                if self.method != "pbvs" or sensors_fresh(meta, self._now(), self.search_config)[0]:
                    selected.detections = [d]
                if self._get_detection_attr(d, 'table_frame_valid', False) and sensors_fresh(meta, self._now(), self.search_config)[0]:
                    self._last_target_xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                                                      self._get_detection_attr(d, 'table_y_m'),
                                                      self._get_detection_attr(d, 'table_z_m')])
            # Empty array immediately stops the managed servo for a brief miss,
            # while the state machine waits for its loss persistence threshold.
            self.pub_locked.publish(selected)
        self._search_debug()

    def _search_debug(self):
        now = self._now()
        if now-self._last_debug < 1.0:
            return
        self._last_debug = now
        f, p = self.ap.latest, self.ap
        self.pub_search_metrics.publish(String(data=json.dumps({
            "stamp": now, "current_state": p.state,
            "search_mode": p.state if p.state in p.SEARCH else "none",
            "search_index": p.index, "no_target_counter": p.no_target,
            "N_tracks": f.tracks if f else 0,
            "N_candidates": f.candidates if f else 0,
            "N_clusters": f.clusters if f else 0,
            "state_entries": dict(self._search_transition_counts),
            "fruit_field_ready": self._fruit_field_ready,
            "N_accepted": self._latest_meta["n_accepted"] if self._latest_meta else 0,
            "N_eligible": len(f.targets) if f else 0,
            "locked_track_id": p.locked,
            "target_age": now-p.locked_seen if p.locked_seen is not None else None,
            "reacquire_attempt": p.reacquire_attempt,
            "last_search_failure_reason": p.failure})))

    def _settle_search(self):
        c, start, quiet = self.search_config, self._now(), None
        last_log = -float("inf")
        self.ap.begin_view()
        while rclpy.ok() and self._now()-start < c.search_motion_timeout_s:
            self._zero_arm()
            self._update_perception()
            ok, reason = self._search_health(sensors=False)
            velocity = (float(np.linalg.norm(self._joint_velocity))
                        if self._joint_velocity is not None else None)
            if getattr(self, "pick_diagnostics", False) and self._now()-last_log >= 1.0:
                last_log = self._now()
                self.get_logger().info("SETTLE_DIAGNOSTIC " + json.dumps(dict(
                    stamp=self._now(), elapsed_s=self._now()-start,
                    health_ok=ok, health_reason=reason,
                    joint_age_s=self._now()-self._joint_stamp,
                    controller_age_s=self._now()-self._health_at,
                    joint_velocity_norm_rad_s=velocity,
                    velocity_limit_rad_s=c.search_settle_velocity_rad_s,
                    quiet_s=self._now()-quiet if quiet is not None else 0.0,
                    quiet_required_s=c.search_settle_time_s,
                    timeout_s=c.search_motion_timeout_s)))
            if ok and self._joint_velocity is not None and np.linalg.norm(self._joint_velocity) < c.search_settle_velocity_rad_s:
                quiet = self._now() if quiet is None else quiet
                if self._now()-quiet >= c.search_settle_time_s:
                    self.ap.settled(self._now())
                    return True
            else:
                quiet = None
            self._sleep(1/self.rate_hz)
        return False

    def _search_move(self, goal):
        """Validate full path, then bounded feedback execution; zero on EVERY exit."""
        if self._servo_owned or self.ap.state not in (*self.ap.SEARCH, "retreat", "search_next", "recovery"):
            return False, "search motion forbidden in state " + self.ap.state
        if self._planner is None:
            return False, getattr(self, "_planner_error", "planner unavailable")
        self._update_perception()
        if self.ap.state not in (*self.ap.SEARCH, "retreat", "search_next", "recovery"):
            return False, "accepted target arrived before motion; search cancelled"
        ok, why = self._search_health()
        if not ok:
            return False, why
        points = [self._last_target_xyz] if self._last_target_xyz is not None else []
        plan, why = self._planner.plan(np.asarray(self.q), goal, points)
        if plan is None:
            return False, why
        self._update_perception()
        if self.ap.state not in (*self.ap.SEARCH, "retreat", "search_next", "recovery"):
            return False, "accepted target arrived during planning; search cancelled"
        traj, dt, vmax, amax = plan
        motion_reference = np.asarray(self.q).copy()
        c = self.search_config
        self.ap.begin_view()
        motion_state = self.ap.state
        previous_velocity = np.zeros(len(self.q))
        start, previous_time = self._now(), self._now()
        try:
            # Time-indexed trajectory: validation latency must not turn missed
            # timer ticks into a burst of commands. Finish on measured position.
            while rclpy.ok() and self._now()-start < c.search_motion_timeout_s:
                self._update_perception()
                self.ap.tick(self._now())
                if motion_state in self.ap.SEARCH and self.ap.state != motion_state:
                    return False, "search deadline exhausted during motion"
                ok, why = self._search_health()
                if not ok:
                    return False, why
                elapsed = self._now()-start
                idx = min(int(elapsed/dt), len(traj)-1)
                q = np.asarray(self.q).copy()
                if idx == len(traj)-1 and np.max(np.abs(goal-q)) < c.search_arrive_tol_rad:
                    return True, "reached"
                if np.max(np.abs(traj[idx]-q)) > c.search_tracking_error_rad:
                    return False, "trajectory tracking error > %.3f rad" % c.search_tracking_error_rad
                step_dt = min(max(self._now()-previous_time, 1/self.rate_hz), 2/self.rate_hz)
                desired_v = np.clip((traj[min(idx+1, len(traj)-1)]-q)/dt, -vmax, vmax)
                velocity = np.clip(desired_v, previous_velocity-amax*step_dt, previous_velocity+amax*step_dt)
                # Clamp actual jaw AND camera speed using their measured FK.
                q_next = q + velocity*step_dt
                speed = max(np.linalg.norm(K.jaw_position(q_next, self.gripper_len)-K.jaw_position(q, self.gripper_len)),
                            np.linalg.norm(V.camera_pose(q_next)[1]-V.camera_pose(q)[1]))/step_dt
                if speed > c.search_cartesian_velocity_mps:
                    velocity *= c.search_cartesian_velocity_mps/speed
                    q_next = q+velocity*step_dt
                if np.max(np.abs(velocity-previous_velocity)) > amax*step_dt+1e-9:
                    return False, "Cartesian and joint acceleration constraints conflict"
                ok, why = self._planner.check_point(q_next, motion_reference, points)
                if not ok:
                    return False, why
                self.cmd.publish(q, q_next, step_dt)
                previous_velocity, previous_time = velocity, self._now()
                self._record_executed()
                self._sleep(1/self.rate_hz)
            return False, "motion timeout"
        finally:
            self._zero_arm()

    def _observe_view(self):
        start, state = self._now(), self.ap.state
        while rclpy.ok() and self._now()-start < self.search_config.search_observation_timeout_s:
            self._zero_arm()
            self._update_perception()
            self.ap.tick(self._now())
            if self.ap.state != state or self.ap.observations >= self.search_config.search_observation_frames:
                return
            self._sleep(1/self.rate_hz)
        self.ap.skipped("fresh observation timeout")

    def _return_observation(self):
        # Break the return into bounded steps; each segment is planned/checked
        # from measured state. The destination remains the SAVED reference.
        if self._observation_q is None or self._planner is None:
            return False
        start = self._now()
        while self._now()-start < self.search_config.max_search_time_s:
            q = np.asarray(self.q).copy()
            delta = self._observation_q-q
            if np.max(np.abs(delta)) < self.search_config.search_arrive_tol_rad:
                return self._settle_search()
            fraction = 1.0
            while fraction > 1/128:
                goal = q+fraction*delta
                if max(np.linalg.norm(K.jaw_position(goal, self.gripper_len)-K.jaw_position(q, self.gripper_len)),
                       np.linalg.norm(V.camera_pose(goal)[1]-V.camera_pose(q)[1])) <= self.search_config.max_search_cartesian_step_m:
                    break
                fraction /= 2
            ok, why = self._search_move(goal)
            if not ok:
                self.ap.skipped("safe return refused: " + why)
                return False
        return False

    def _search_one_view(self):
        mode = self.ap.state
        if self._reference_mode != mode:
            self._reference_mode = mode
            self._search_reference = np.array(self._observation_q if mode == "global_search" else self.q, copy=True)
            if mode == "reacquire":
                self.ap.search_started = self._now()
                # Retreat along the saved tool direction; no accumulated steps.
                offset = -self.search_config.reacquire_retreat_m*K.tool_axis(self._search_reference)
                if self._planner is not None:
                    goal, why = self._planner.pose(self._search_reference, (*offset, 0.0))
                    ok, why = self._search_move(goal) if goal is not None else (False, why)
                    if ok and self._settle_search():
                        self._search_reference = np.array(self.q, copy=True)
                    else:
                        self.ap.skipped("reacquire retreat skipped: " + why)
        offset = self.ap.next_view(self._now())
        if offset is None:
            return
        self.get_logger().info("%s %d/%d offset=(%+.3f,%+.3f,%+.3f) m" %
                               (mode, self.ap.index, len(pattern(self.search_config, mode)), *offset[:3]))
        if self._planner is None:
            ok, why = False, getattr(self, "_planner_error", "planner unavailable")
        else:
            goal, why = self._planner.pose(self._search_reference, offset)
            ok, why = self._search_move(goal) if goal is not None else (False, why)
        if not ok:
            self.ap.skipped(why)
            self.get_logger().warning("%s pose %d skipped: %s" % (mode, self.ap.index, why))
        if self.ap.state != mode:
            return
        if not self._settle_search():
            self.ap.go("recovery", "robot failed to settle after search/skip")
            return
        self._observe_view()

    def _perceive_and_approach(self):
        self.ap.detect(self._now())
        self._reference_mode = None
        self._send_grip(self.grip_open)
        start, approach_elapsed, last = self._now(), 0.0, self._now()
        # A failed reacquisition can return to DETECT once within this bounded
        # attempt. It cannot reset the overall attempt deadline indefinitely.
        deadline = self.servo_timeout + 2*self.search_config.max_search_time_s
        while rclpy.ok() and self._now()-start < deadline:
            now = self._now()
            if self.ap.state == "approach":
                approach_elapsed += now-last
            last = now
            self._update_perception()
            self.ap.tick(now)
            state = self.ap.state
            if state != "approach" and self._servo_owned:
                if not self._servo_switch(False):
                    return False, "servo stop not acknowledged"
            if state == "select_target":
                self.converged = False
                self._reference_mode = None
                self.ap.go("approach", "locked track=%s" % self.ap.locked)
                if not self._servo_switch(True):
                    return False, "servo enable not acknowledged"
            elif state == "approach":
                if not self._servo_owned:
                    self.converged = False
                    self._reference_mode = None
                    if not self._servo_switch(True):
                        return False, "servo enable not acknowledged"
                if approach_elapsed >= self.servo_timeout:
                    self.ap.go("recovery", "servo approach timeout")
                elif self.converged and self.ap.latest and self.ap.locked in self.ap.latest.targets and self.ap.loss == 0:
                    if not self._servo_switch(False):
                        return False, "servo stop not acknowledged"
                    self.ap.begin_view()
                    if not self._settle_search():
                        self.ap.go("recovery", "pregrasp did not settle")
                    else:
                        self.ap.final_verify(self._now())
            elif state in self.ap.SEARCH:
                self._search_one_view()
            elif state == "retreat":
                if not self._return_observation():
                    self.ap.go("recovery", "safe retreat unavailable; holding")
                else:
                    self._reference_mode = None
                    self.ap.detect(self._now())
            elif state == "grasp":
                return True, "verified"
            elif state == "recovery":
                self._zero_arm()
                return False, self.ap.failure or "search/approach exhausted"
            else:
                self._zero_arm()
            self._sleep(1/self.rate_hz)
        self._servo_switch(False)
        self.ap.go("recovery", "bounded pick attempt deadline")
        return False, "pick attempt timeout"
