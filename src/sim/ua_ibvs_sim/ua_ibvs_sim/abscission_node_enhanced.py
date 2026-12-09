#!/usr/bin/env python3
"""
Enhanced abscission node with combined failure envelope (tension + bending + torsion).

This replaces the simple stretch/moment criterion with a physical interaction envelope:
  (F_tens / F_tens_lim)^2 + (M_bend / M_bend_lim)^2 + (T_tors / T_tors_lim)^2 >= 1.0

Supports both pull-and-twist and bend-and-snap picking motions.

Reads pedicel loads from:
- Knuckle joint angles (bending moment)
- Fruit stretch from pose stream (tension)
- Torsion: computed by the PedicelBreak plugin (break_eval sim, the default)
  from the knuckle joint's transmitted torque along the pedicel axis
  (readiness T3.5); reported here from its events. break_eval node has no
  torsion source and evaluates T = 0, and says so at startup.

Logs peak detachment force/torque per pick.
"""
import json
import math
import os
import yaml
import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String, Float64MultiArray
from geometry_msgs.msg import WrenchStamped
from ament_index_python.packages import get_package_share_directory

from ua_ibvs_sim.link_poses import LinkPoseCache
from ua_ibvs_sim import abscission_events
from ua_ibvs_sim import gz_services
from ua_ibvs_sim.fruit_field import ABSCISSION_ARM_TOPIC, ABSCISSION_STATE_TOPIC

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def parse_plugin_state(data):
    """harvest::PedicelBreak's state line, "kind|fruit|key=value|...", as
    (kind, fruit, {key: value}); values stay strings."""
    kind, _, rest = data.partition("|")
    fields = rest.split("|")
    return kind, fields[0], dict(f.split("=", 1) for f in fields[1:] if "=" in f)


class PedicelData:
    __slots__ = ("name", "anchor_id", "threshold_n", "attached", "over_ticks",
                 "peak_tensile_n", "peak_bending_nm", "peak_torsional_nm",
                 "rest_pose", "rest_angles", "detach_time", "damped", "bend_lim")

    def __init__(self, name, anchor_id, threshold_n):
        self.name = name
        self.anchor_id = anchor_id
        self.threshold_n = threshold_n  # base tensile limit
        self.attached = True
        self.over_ticks = 0
        self.peak_tensile_n = 0.0
        self.peak_bending_nm = 0.0
        self.peak_torsional_nm = 0.0
        self.rest_pose = None
        self.rest_angles = None
        self.detach_time = None
        self.damped = False
        self.bend_lim = None         # per-fruit bending limit (ripeness hook), N m


class AbscissionNodeEnhanced(Node):
    def __init__(self):
        super().__init__(abscission_events.NODE_NAME)
        
        pkg = get_package_share_directory("ua_ibvs_sim")
        
        self.declare_parameter("world", "ibvs_bench")
        self.declare_parameter("anchors", os.path.join(pkg, "config", "fruit_anchors.yaml"))
        self.declare_parameter("physics_config", os.path.join(pkg, "config", "fruit_physics.yaml"))
        self.declare_parameter("name_prefix", "fruit_")
        self.declare_parameter("enabled", True)
        self.declare_parameter("rate", 50.0)
        self.declare_parameter("joint_states_topic", "/plant/joint_states")
        self.declare_parameter("settle_s", 8.0)
        self.declare_parameter("verify_s", 5.0)
        self.declare_parameter("verify_distance_m", 0.05)
        # Which key the knuckle angles are looked up by. The joint names carry
        # the anchor ID (p00_t00_f00_abscission_x); PedicelData.anchor_id holds
        # the anchor NAME (fruit_00). "id" (default, fruit layer v6 step H,
        # user decision 2026-10-26) maps the name to its id; "name" restores
        # the old lookup, which never matched, so bending was always 0.
        self.declare_parameter("knuckle_key", "id")
        # v6 step H, plant model fix (user approval 2026-10-26):
        # bend_reference rest: the bend is the knuckle angle MINUS that fruit's
        # own resting angle under gravity (learned when the plant is static);
        # zero restores the raw joint angle.
        self.declare_parameter("bend_reference", "rest")
        # physics (default): pedicel_failure.bending_limit_nm for every fruit.
        # anchors_meta: the anchor table's own meta.detach_bending_moment_Nm,
        # which derive_pedicel_meta derives for THAT table's cultivar (plants
        # of other cultivars, plant-model validation). The ripeness hook still
        # overrides either per stage.
        self.declare_parameter("bend_limit_source", "physics")
        # settle_mode static: no fruit may break until the whole plant is
        # static -- every pedicel/knuckle joint below settle_joint_vel_rad_s and
        # every fruit below settle_fruit_vel_m_s for settle_hold_s -- and the
        # rest angles/poses are learned at that moment; after settle_max_s it
        # enables anyway and says so. time restores the fixed settle_s.
        self.declare_parameter("settle_mode", "static")
        self.declare_parameter("settle_joint_vel_rad_s", 0.02)
        self.declare_parameter("settle_fruit_vel_m_s", 0.002)
        self.declare_parameter("settle_hold_s", 1.0)
        self.declare_parameter("settle_max_s", 60.0)
        # and not before fruit_field says the whole crop is hung
        self.declare_parameter("settle_wait_field_ready", True)
        # v6 step 1 (user decision 2026-10-28): where the envelope is checked.
        # sim (default): harvest::PedicelBreak, inside the physics loop, every
        # step; this node arms it when breaking would be enabled and relays its
        # detach events. Needs fruit_field pedicel_plugin harvest and the two
        # /abscission topics bridged. node restores the check here, at `rate`.
        # hold_ticks counts evaluations either way: physics steps under sim.
        self.declare_parameter("break_eval", "sim")
        self.declare_parameter("arm_retry_s", 1.0)      # sim s between re-sends
        self.declare_parameter("arm_timeout_s", 10.0)   # sim s before it says so
        
        def p(n):
            return self.get_parameter(n).value
        
        self.world = p("world")
        self.prefix = p("name_prefix")
        self.enabled = bool(p("enabled"))
        self.settle_s = float(p("settle_s"))
        self.verify_s = float(p("verify_s"))
        self.verify_distance_m = float(p("verify_distance_m"))
        self.knuckle_key = str(p("knuckle_key"))
        self.bend_reference = str(p("bend_reference"))
        self.settle_mode = str(p("settle_mode"))
        if self.bend_reference not in ("rest", "zero") or self.settle_mode not in ("static", "time"):
            raise ValueError("bend_reference must be rest|zero and settle_mode static|time, not "
                             "%r / %r" % (self.bend_reference, self.settle_mode))
        self.settle_joint_vel = float(p("settle_joint_vel_rad_s"))
        self.settle_fruit_vel = float(p("settle_fruit_vel_m_s"))
        self.settle_hold = float(p("settle_hold_s"))
        self.settle_max = float(p("settle_max_s"))
        self._joint_vel = {}         # pedicel/knuckle joint name -> |velocity|
        self._field_ready = not bool(p("settle_wait_field_ready"))
        if not self._field_ready:
            self.create_subscription(
                Bool, "/fruit_field/ready",
                lambda m: setattr(self, "_field_ready", self._field_ready or bool(m.data)),
                LATCHED)
        self.break_eval = str(p("break_eval"))
        if self.break_eval not in ("sim", "node"):
            raise ValueError("break_eval must be sim or node, not %r" % self.break_eval)
        self.arm_retry = float(p("arm_retry_s"))
        self.arm_timeout = float(p("arm_timeout_s"))
        self._pedicel_fruit = None   # fruit_field's ACTIVE fruit: they carry the plugin
        self._armed = {}             # fruit -> its "armed" state fields
        self._arm_first = self._arm_sent = self._arm_warned = None
        self._still_since = None
        self.settled_at = None
        self._ready_at = None
        if self.knuckle_key not in ("id", "name"):
            raise ValueError("knuckle_key must be id or name, not %r" % self.knuckle_key)
        
        # Load physics config
        with open(p("physics_config")) as f:
            self.phys = yaml.safe_load(f)["fruit_physics"]
        
        # Failure envelope parameters
        self.tensile_lim = self.phys["pedicel_failure"]["tensile_limit_n"]
        self.bending_lim = self.phys["pedicel_failure"]["bending_limit_nm"]
        self.bending_by_stage = dict(self.phys["pedicel_failure"].get(
            "bending_limit_by_stage_nm") or {})
        self.exp = self.phys["pedicel_failure"]["interaction_exponent"]
        self.hold_ticks = int(self.phys["pedicel_failure"]["hold_ticks"])
        # break_eval sim only: the plugin averages the bend over this window
        # (fruit_physics.yaml bend_filter_s; 0 = none, the node path never had one)
        self.bend_filter_s = float(self.phys["pedicel_failure"].get("bend_filter_s", 0.0))
        
        # Load anchor table
        with open(p("anchors")) as f:
            anchors_doc = yaml.safe_load(f)
        self.anchors = {a["name"]: a for a in anchors_doc["fruit_anchors"]}
        self.anchor_meta = anchors_doc.get("meta", {})
        # The twist limit comes from the anchor meta ONLY (readiness T1.6, user
        # decision 2026-10-29): derive_pedicel_meta transfers the measured
        # 0.09 N m by section modulus exactly as it does the bending moment.
        # fruit_physics' 0.028 N m (an unattributed "30 % of bending") is gone.
        if "detach_twist_moment_Nm" not in self.anchor_meta:
            raise ValueError("%s has no meta.detach_twist_moment_Nm; re-run "
                             "scripts/derive_pedicel_meta.py" % p("anchors"))
        self.torsional_lim = float(self.anchor_meta["detach_twist_moment_Nm"])
        if str(p("bend_limit_source")) == "anchors_meta":
            self.bending_lim = float(self.anchor_meta["detach_bending_moment_Nm"])
        elif str(p("bend_limit_source")) != "physics":
            raise ValueError("bend_limit_source must be physics or anchors_meta")
        
        # Knuckle stiffness from anchor meta
        self.k_knuckle = self.anchor_meta.get("k_knuckle_Nm_per_rad", 0.169153177)
        self.detach_moment = self.anchor_meta.get("detach_bending_moment_Nm", 0.093789)
        
        # Series stiffness for tension estimate
        self.k_series = self.anchor_meta.get("k_series_N_per_m_mean", 6.3746)
        
        # Pose cache (subscribes to /sim/link_poses and /sim/link_poses_all internally)
        self.poses = LinkPoseCache(self)
        
        # Subscriptions
        qos_sensor = 10
        self.create_subscription(JointState, p("joint_states_topic"), self._on_joints, qos_sensor)
        self.create_subscription(WrenchStamped, "/gripper/wrist_wrench", self._on_wrist_wrench, qos_sensor)
        
        # Publishers
        self.pub_status = self.create_publisher(String, "~/status", 1)
        self.pub_events = self.create_publisher(String, "~/events", 10)
        self.pub_detach_metrics = self.create_publisher(Float64MultiArray, "~/detach_metrics", 10)
        # Latched: true once the plant is static AND (break_eval sim) every
        # pedicel plugin acknowledged its arm line. pick_place's search waits
        # for it (active_search search_require_breaking_enabled).
        self.pub_enabled = self.create_publisher(Bool, "~/breaking_enabled", LATCHED)
        self.pub_enabled.publish(Bool(data=False))
        self.breaking_enabled = False
        if self.break_eval == "sim":
            self.pub_arm = self.create_publisher(String, ABSCISSION_ARM_TOPIC, 10)
            self.create_subscription(String, ABSCISSION_STATE_TOPIC, self._on_plugin_state, 200)
            self.create_subscription(String, "/fruit_field/startup_metrics_json",
                                     self._on_field_summary, LATCHED)

        # State
        self.pedicels = {}
        self._joint_angles = {}  # anchor_id -> (tx, ty)
        self._joint_t0 = None
        self._joint_warned = False
        self._wrist_wrench = None
        self._pending = {}  # name -> detach_time
        
        # Timer
        hz = float(p("rate"))
        self.create_timer(1.0 / hz, self._tick)
        self.create_timer(1.0, self._publish_status)
        
        self.get_logger().info(
            f"abscission_node_enhanced: criterion=ENVELOPE, "
            f"F_lim={self.tensile_lim:.2f}N, M_lim={self.bending_lim:.4f}Nm, "
            f"T_lim={self.torsional_lim:.4f}Nm, exp={self.exp}, hold={self.hold_ticks}, "
            f"bend_filter={self.bend_filter_s * 1000:.0f}ms (sim only), "
            f"break_eval={self.break_eval} "
            f"({'every physics step, in the simulator; torsion from the knuckle joint wrench' if self.break_eval == 'sim' else 'here, at the node rate; TORSION NOT AVAILABLE (T = 0)'})")
    
    def _on_joints(self, msg):
        """Cache abscission joint angles by anchor id."""
        if self._joint_t0 is None:
            self._joint_t0 = self.get_clock().now().nanoseconds * 1e-9
            self.get_logger().info(f"First joint state at sim t={self._joint_t0:.1f}s, {len(msg.name)} joints")
        
        if msg.velocity:
            for n, v in zip(msg.name, msg.velocity):
                if "_abscission_" in n or "_pj" in n:
                    self._joint_vel[n] = abs(float(v))
        for n, q in zip(msg.name, msg.position):
            if n.endswith("_abscission_x"):
                fid = n[:-len("_abscission_x")]
                tx, ty = self._joint_angles.get(fid, (0.0, 0.0))
                self._joint_angles[fid] = (float(q), ty)
            elif n.endswith("_abscission_y"):
                fid = n[:-len("_abscission_y")]
                tx, ty = self._joint_angles.get(fid, (0.0, 0.0))
                self._joint_angles[fid] = (tx, float(q))
    
    def _on_wrist_wrench(self, msg):
        self._wrist_wrench = msg.wrench
    
    def _threshold_for(self, name):
        """Per-fruit detachment force from anchor table."""
        a = self.anchors.get(self._anchor_name(name))
        if a is None:
            return self.tensile_lim
        return float(a.get("detach_force_N", self.tensile_lim))
    
    def _anchor_name(self, fruit_name):
        try:
            i = int(fruit_name[len(self.prefix):])
            keys = sorted(self.anchors)
            return keys[i] if 0 <= i < len(keys) else None
        except Exception:
            return None
    
    def _knuckle_id(self, pd):
        """The key of pd's knuckle angles in _joint_angles (see knuckle_key)."""
        if self.knuckle_key == "name":
            return pd.anchor_id
        return self.anchors.get(pd.anchor_id, {}).get("id", pd.anchor_id)

    def _get_knuckle_moment(self, pd):
        """Get bending moment at knuckle from joint angles."""
        th = self._joint_angles.get(self._knuckle_id(pd))
        if th is None:
            return None, None
        if self.bend_reference == "rest":
            r = pd.rest_angles or (0.0, 0.0)
            th = (th[0] - r[0], th[1] - r[1])
        theta = math.hypot(th[0], th[1])
        return self.k_knuckle * theta, theta
    
    def _get_tension_from_stretch(self, pd):
        """Estimate tensile force from fruit stretch."""
        if pd.rest_pose is None or not self.poses.has(pd.name):
            return None
        pos = self.poses.position(pd.name)
        if pos is None:
            return None
        stretch = np.linalg.norm(np.array(pos) - np.array(pd.rest_pose))
        return self.k_series * stretch, stretch
    
    def _get_torsion(self, pd):
        """Torsion for break_eval node: none available, 0.

        The twist is a constraint reaction in this plant (no twist joint), and
        only the simulator sees it: under break_eval sim the PedicelBreak
        plugin evaluates it every step (harvest_gazebo_plugins TwistMoment,
        readiness T3.5). This node has no wrench of the pedicel to read.
        """
        return 0.0
    
    def _bend_limit(self, pd):
        """Bending limit for this fruit: the ripeness hook's value for its
        stage when one is configured, else bending_limit_nm."""
        if pd.bend_lim is None:
            a = self.anchors.get(pd.anchor_id, {})
            pd.bend_lim = float(self.bending_by_stage.get(a.get("ripeness"), self.bending_lim))
        return pd.bend_lim

    def _check_envelope(self, pd):
        """Check combined failure envelope."""
        # Tensile from stretch
        tensile, stretch = self._get_tension_from_stretch(pd) or (0.0, 0.0)
        
        # Bending from knuckle
        bending, theta = self._get_knuckle_moment(pd)
        if bending is None:
            bending, theta = 0.0, 0.0
        
        # Torsion
        torsional = self._get_torsion(pd) or 0.0
        
        # Update peaks (handle None)
        pd.peak_tensile_n = max(pd.peak_tensile_n, tensile)
        pd.peak_bending_nm = max(pd.peak_bending_nm, bending or 0.0)
        pd.peak_torsional_nm = max(pd.peak_torsional_nm, torsional)
        
        # Per-fruit limits (tensile from anchor table, others from config)
        F_lim = pd.threshold_n
        M_lim = self._bend_limit(pd)
        T_lim = self.torsional_lim
        
        # Interaction envelope
        ratio = (tensile / F_lim)**self.exp + (bending / M_lim)**self.exp + (torsional / T_lim)**self.exp
        
        return ratio >= 1.0, ratio, tensile, bending, torsional, stretch, theta
    
    def _tick(self):
        if not self.enabled:
            return
        
        sim_time = self.get_clock().now().nanoseconds * 1e-9
        seen = self.poses.matching(self.prefix)
        if self.settle_mode == "static" and self.settled_at is None:
            # adopt everything seen, but nothing can break before the plant
            # is static (rest angles are learned at that moment, below)
            for name in sorted(seen):
                if name not in self.pedicels:
                    pd = PedicelData(name, self._anchor_name(name), self._threshold_for(name))
                    self.pedicels[name] = pd
                    self.get_logger().info(f"Adopted {name}: anchor={pd.anchor_id}, "
                                           f"F_lim={pd.threshold_n:.2f}N")
            why = self._still(seen)
            if why is None:
                self._still_since = self._still_since if self._still_since is not None else sim_time
            else:
                self._still_since = None
            ready = (self._still_since is not None
                     and sim_time - self._still_since >= self.settle_hold and seen)
            # the timeout runs from fruit_field's ready, never before it: MEASURED
            # (plantfix/fixed1) a crop that took 165 s sim to hang had its rest
            # poses learned mid-spawn and 12 fruit tripped the tension term
            if self._field_ready and self._ready_at is None:
                self._ready_at = sim_time
            timed_out = self._ready_at is not None and sim_time - self._ready_at >= self.settle_max
            if ready or timed_out:
                self.settled_at = sim_time
                for name, pd in self.pedicels.items():
                    pos = self.poses.position(name)
                    if pos is not None:
                        pd.rest_pose = tuple(pos)
                    pd.rest_angles = self._joint_angles.get(self._knuckle_id(pd), (0.0, 0.0))
                then = ("breaking enabled" if self.break_eval == "node"
                        else "arming the pedicel plugins")
                if ready:
                    self.get_logger().info(
                        f"plant static at sim t={sim_time:.2f}s (joints < "
                        f"{self.settle_joint_vel} rad/s, fruit < {self.settle_fruit_vel} m/s for "
                        f"{self.settle_hold} s): rest angles learned, {then}")
                else:
                    self.get_logger().warn(
                        f"plant NOT static by settle_max_s={self.settle_max}s ({why}); rest "
                        f"angles learned now and {then} anyway")
            return

        if self.break_eval == "sim":
            self._tick_sim(seen, sim_time)
            return
        if not self.breaking_enabled and (self.settle_mode == "static" or sim_time >= self.settle_s):
            self._enable_breaking(sim_time, "checked here at %.0f Hz" % float(self.get_parameter("rate").value))

        for name in sorted(seen):
            pd = self.pedicels.get(name)
            if pd is None:
                anchor = self._anchor_name(name)
                threshold = self._threshold_for(name)
                pd = PedicelData(name, anchor, threshold)
                self.pedicels[name] = pd
                self.get_logger().info(f"Adopted {name}: anchor={anchor}, F_lim={threshold:.2f}N")
            
            if not pd.attached:
                self._verify_detached(pd, sim_time)
                continue
            
            pos = self.poses.position(name)
            if pos is None:
                continue
            
            # Learn rest pose: after settle_s (settle_mode time), or at once for a
            # fruit first seen after the plant was found static (static)
            if pd.rest_pose is None:
                if self.settle_mode == "time" and sim_time < self.settle_s:
                    continue
                pd.rest_pose = tuple(pos)
                pd.rest_angles = self._joint_angles.get(self._knuckle_id(pd), (0.0, 0.0))
                self.get_logger().info(f"{name} rest pose learned at {pd.rest_pose}")
                continue
            
            # Check failure envelope
            failed, ratio, tensile, bending, torsional, stretch, theta = self._check_envelope(pd)
            
            if failed:
                pd.over_ticks += 1
                if pd.over_ticks >= self.hold_ticks:
                    self._detach(pd, sim_time, tensile, bending, torsional, stretch, theta, ratio)
            else:
                pd.over_ticks = 0
    
    def _still(self, seen):
        """None when every pedicel/knuckle joint and every fruit is below the
        settle thresholds, else the first measured value over its threshold."""
        if not self._field_ready:
            return "fruit_field not ready"
        if not self._joint_vel:
            return "no joint velocities yet"
        n, w = max(self._joint_vel.items(), key=lambda kv: kv[1])
        if w >= self.settle_joint_vel:
            return "joint %s %.4f rad/s >= %.4f" % (n, w, self.settle_joint_vel)
        for name in seen:
            v, _ = self.poses.velocity(name)
            if v is not None and math.sqrt(sum(c * c for c in v)) >= self.settle_fruit_vel:
                return "fruit %s %.4f m/s >= %.4f" % (
                    name, math.sqrt(sum(c * c for c in v)), self.settle_fruit_vel)
        return None

    def _enable_breaking(self, sim_time, how):
        self.breaking_enabled = True
        self.pub_enabled.publish(Bool(data=True))
        self.get_logger().info(f"breaking enabled at sim t={sim_time:.2f}s ({how})")

    def _adopt(self, name):
        pd = self.pedicels.get(name)
        if pd is None:
            pd = PedicelData(name, self._anchor_name(name), self._threshold_for(name))
            self.pedicels[name] = pd
            self.get_logger().info(f"Adopted {name}: anchor={pd.anchor_id}, F_lim={pd.threshold_n:.2f}N")
        return pd

    def _tick_sim(self, seen, sim_time):
        """break_eval sim: the envelope is checked by harvest::PedicelBreak every
        physics step. Here: arm the plugins once breaking is due (re-sent every
        arm_retry_s until each acknowledges; nothing is lost if a sample is),
        enable breaking when every pedicel fruit has, and verify detaches."""
        due = self.settle_mode == "static" or sim_time >= self.settle_s
        for name in sorted(set(seen) | (self._pedicel_fruit or set())):
            pd = self._adopt(name)
            if not pd.attached:
                self._verify_detached(pd, sim_time)
            elif due and pd.rest_pose is None:
                pos = self.poses.position(name)
                if pos is not None:
                    pd.rest_pose = tuple(pos)
        if not due:
            return
        if self._arm_first is None:
            self._arm_first = sim_time
        if self._pedicel_fruit is None:
            self._arm_overdue(sim_time, "no fruit_field startup summary, which names the "
                                        "fruit that carry the pedicel plugin")
            return
        todo = sorted(n for n in self._pedicel_fruit
                      if n not in self._armed and self.pedicels[n].attached)
        if not todo:
            if not self.breaking_enabled:
                self._enable_breaking(sim_time, "%d pedicel plugins armed, envelope checked "
                                      "every physics step" % len(self._armed))
            return
        if self._arm_sent is None or sim_time - self._arm_sent >= self.arm_retry:
            self.pub_arm.publish(String(data="\n".join(
                self._arm_line(self.pedicels[n]) for n in todo)))
            if self._arm_sent is None:
                self.get_logger().info(f"arming {len(todo)} pedicel plugins at sim t={sim_time:.2f}s")
            self._arm_sent = sim_time
        self._arm_overdue(sim_time, "%d of %d pedicel plugins not armed (%s)" % (
            len(todo), len(self._pedicel_fruit), ", ".join(todo[:6])))

    def _arm_overdue(self, sim_time, why):
        late = sim_time - self._arm_first
        if late >= self.arm_timeout and (self._arm_warned is None
                                         or sim_time - self._arm_warned >= self.arm_timeout):
            self._arm_warned = sim_time
            self.get_logger().error(
                f"breaking NOT enabled {late:.1f}s (sim) after it was due (arm_timeout_s "
                f"{self.arm_timeout}): {why}. break_eval sim needs fruit_field "
                f"pedicel_plugin harvest and {ABSCISSION_ARM_TOPIC} / {ABSCISSION_STATE_TOPIC} "
                f"bridged; break_eval node restores the check here")

    def _arm_line(self, pd):
        """harvest::PedicelBreak's arm line (PedicelEnvelope.hh FindArm): this
        node's own per-fruit limits, so the two evaluators share one source."""
        return "%s %s %s %.9g %.9g %.9g %.9g %.9g %.9g %d %.9g" % (
            pd.name, self._knuckle_id(pd), self.bend_reference, self.k_knuckle,
            self._bend_limit(pd), pd.threshold_n, self.k_series, self.torsional_lim,
            self.exp, self.hold_ticks, self.bend_filter_s)

    def _on_field_summary(self, msg):
        try:
            records = json.loads(msg.data).get("records") or {}
        except ValueError as exc:
            self.get_logger().error(f"fruit_field startup summary unreadable: {exc}")
            return
        self._pedicel_fruit = {n for n, r in records.items() if r.get("outcome") == "ACTIVE"}
        self.get_logger().info(f"{len(self._pedicel_fruit)} of {len(records)} fruit carry a "
                               f"pedicel plugin (fruit_field outcome ACTIVE)")

    def _on_plugin_state(self, msg):
        kind, name, kv = parse_plugin_state(msg.data)
        pd = self.pedicels.get(name)
        if kind == "armed":
            if name not in self._armed:
                # one call site per severity (rclpy refuses a site that changes
                # level between calls; see grasp_sequencer_node._weld)
                msg = (f"{name} pedicel plugin armed: rest {kv.get('rest_x')} {kv.get('rest_y')} rad, "
                       f"knuckle joints {kv.get('joints')}")
                if kv.get("joints") == "found":
                    self.get_logger().info(msg)
                else:
                    self.get_logger().error(msg)
            self._armed[name] = kv
            if pd is not None:
                pd.peak_tensile_n = max(pd.peak_tensile_n, float(kv.get("peak_F", 0.0)))
                pd.peak_bending_nm = max(pd.peak_bending_nm, float(kv.get("peak_M", 0.0)))
                pd.peak_torsional_nm = max(pd.peak_torsional_nm, float(kv.get("peak_T", 0.0)))
        elif kind == "detach" or (kind == "severed" and "ratio" in kv):
            # the severed replay repeats the detach record, so a lost event
            # is recovered from the next replay with its exact values
            if pd is not None and pd.attached:
                if kind == "severed":
                    self.get_logger().warn(f"{name}: detach event recovered from the pedicel "
                                           f"plugin's severed replay (the event itself was lost)")
                self._sim_detached(pd, kv)
        elif kind == "error":
            self.get_logger().error(f"pedicel plugin {name}: {msg.data}")
        elif kind == "removed":
            self.get_logger().info(f"{name} removed from the scene by its pedicel plugin at sim "
                                   f"t={kv.get('t')}s (remove_detached_fruit, benches only)")
        elif kind in ("severed", "detached") and pd is not None and pd.attached:
            sim_time = self.get_clock().now().nanoseconds * 1e-9
            pd.attached, pd.detach_time = False, sim_time
            self._pending[name] = sim_time
            self.get_logger().warn(f"{name}: pedicel plugin reports {kind} with no detach event "
                                   f"received; marked detached at sim t={sim_time:.2f}s")

    def _sim_detached(self, pd, kv):
        """A break the plugin made: same event and metrics as _detach, with the
        plugin's own values (and its timing: first step over, steps held)."""
        def f(k):
            return float(kv.get(k, "nan"))
        t = f("t")
        pd.attached, pd.detach_time = False, t
        pd.peak_tensile_n = max(pd.peak_tensile_n, f("peak_F"))
        pd.peak_bending_nm = max(pd.peak_bending_nm, f("peak_M"))
        pd.peak_torsional_nm = max(pd.peak_torsional_nm, f("peak_T"))
        self._pending[pd.name] = self.get_clock().now().nanoseconds * 1e-9
        msg = (f"detach|{pd.name}|"
               f"envelope={f('F'):.2f}/{f('F_lim'):.2f}N + "
               f"{f('M'):.6f}/{f('M_lim'):.6f}Nm + "
               f"{f('T'):.6f}/{f('T_lim'):.6f}Nm "
               f"= {f('ratio'):.3f} >= 1.0|"
               f"stretch={f('stretch')*1000:.2f}mm|theta={f('theta'):.3f}rad|"
               f"peak_F={pd.peak_tensile_n:.2f}N|peak_M={pd.peak_bending_nm:.6f}Nm|"
               f"peak_T={pd.peak_torsional_nm:.6f}Nm|t={t:.1f}s|"
               f"eval=sim|t_exact={t:.4f}s|t_first_over={f('t_first_over'):.4f}s|"
               f"steps_over={kv.get('steps_over')}|dt={f('dt'):.4f}s|"
               f"M_raw={f('M_raw'):.6f}Nm|peak_M_raw={f('peak_M_raw'):.6f}Nm|"
               f"filter={f('filter_s') * 1000:.0f}ms/{kv.get('filter_n')}")
        self.pub_events.publish(String(data=msg))
        self.pub_detach_metrics.publish(Float64MultiArray(data=[
            f("F"), f("M"), f("T"), pd.peak_tensile_n, pd.peak_bending_nm,
            pd.peak_torsional_nm, t]))
        self.get_logger().info(f"Abscission: {msg}")

    def _detach(self, pd, sim_time, tensile, bending, torsional, stretch, theta, ratio):
        """Sever pedicel and log metrics."""
        topic = f"/fruit/{pd.name}/detach"
        ok, detail = gz_services.detach(topic)
        pd.attached = False
        pd.detach_time = sim_time
        self._pending[pd.name] = sim_time
        
        # Publish detailed event
        msg = (f"detach|{pd.name}|"
               f"envelope={tensile:.2f}/{pd.threshold_n:.2f}N + "
               f"{bending:.6f}/{self._bend_limit(pd):.6f}Nm + "
               f"{torsional:.6f}/{self.torsional_lim:.6f}Nm "
               f"= {ratio:.3f} >= 1.0|"
               f"stretch={stretch*1000:.2f}mm|theta={theta:.3f}rad|"
               f"peak_F={pd.peak_tensile_n:.2f}N|peak_M={pd.peak_bending_nm:.6f}Nm|"
               f"peak_T={pd.peak_torsional_nm:.6f}Nm|t={sim_time:.1f}s")
        self.pub_events.publish(String(data=msg))
        
        # Publish metrics
        metrics = Float64MultiArray()
        metrics.data = [tensile, bending, torsional, pd.peak_tensile_n, 
                        pd.peak_bending_nm, pd.peak_torsional_nm, sim_time]
        self.pub_detach_metrics.publish(metrics)
        
        if ok:
            self.get_logger().info(f"Abscission: {msg}")
        else:
            self.get_logger().error(f"Abscission: {msg} -- DETACH FAILED: {detail}")
    
    def _verify_detached(self, pd, sim_time):
        sent = self._pending.get(pd.name)
        if sent is None or sim_time - sent < self.verify_s:
            return
        pos = self.poses.position(pd.name)
        if pos is None and self.break_eval == "sim":
            # a bench removes a severed test fruit (fruit_field remove_detached_fruit)
            self.get_logger().info(f"{pd.name} detach confirmed: fruit no longer in the scene")
            del self._pending[pd.name]
            return
        moved = (np.linalg.norm(np.array(pos) - np.array(pd.rest_pose)) 
                 if pos is not None and pd.rest_pose is not None else 0.0)
        if moved < self.verify_distance_m:
            self.get_logger().warn(f"{pd.name} moved only {moved:.4f}m (<{self.verify_distance_m}m) "
                                   f"{self.verify_s}s after detach -- re-sending")
            gz_services.detach(f"/fruit/{pd.name}/detach")
            self._pending[pd.name] = sim_time
        else:
            self.get_logger().info(f"{pd.name} detach confirmed: moved {moved:.4f}m")
            del self._pending[pd.name]
    
    def _publish_status(self):
        att = [n for n, p in self.pedicels.items() if p.attached]
        det = [n for n, p in self.pedicels.items() if not p.attached]
        details = []
        for n in sorted(att)[:6]:
            p = self.pedicels[n]
            details.append(f"{n} F={p.peak_tensile_n:.1f}/{p.threshold_n:.1f}N "
                          f"M={p.peak_bending_nm*1000:.1f}/{self.bending_lim*1000:.1f}mNm "
                          f"T={p.peak_torsional_nm*1000:.1f}/{self.torsional_lim*1000:.1f}mNm")
        armed = ("" if self.break_eval == "node" else
                 f" | armed={len(self._armed)}/{len(self._pedicel_fruit or ())}")
        self.pub_status.publish(String(data=f"attached={len(att)} detached={len(det)} | "
                                       f"{', '.join(details)} | breaking="
                                       f"{'on' if self.breaking_enabled else 'off'}{armed}"))


def main(args=None):
    rclpy.init(args=args)
    node = AbscissionNodeEnhanced()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        # the launch's SIGINT may already have shut the context down; a
        # second shutdown raised and made every clean stop exit 1
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
