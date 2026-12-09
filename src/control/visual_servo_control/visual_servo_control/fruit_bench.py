#!/usr/bin/env python3
"""Floating-jaw grasp bench: one command, fixed seed, headless.

    ros2 run visual_servo_control fruit_bench --ros-args \
        --params-file <share>/config/fruit_bench.yaml \
        --params-file <share>/config/grasp_force.yaml

It starts its own gz server on a world DERIVED from the arm's URDF
(ua_ibvs_sim.fruit_bench_world), its own ros_gz bridge, and runs every
(cultivar, stage, wet, accel level) cell n_per_cell times with fruit drawn by
ua_ibvs_sim.fruit_model from one seed. Each trial:
    open -> spawn pedestal + fruit -> settle -> plan -> close/squeeze/hold
    -> lift -> transport -> dwell -> score -> release -> reset
and writes one CSV row plus a per-trial force/state trace.

WHAT IS MEASURED vs MODELLED, stated because it bounds every number:
  * slip, drop, carried distance, achieved acceleration: MEASURED from the
    simulator's poses and joint states;
  * pad normal force: the controller's pad force F_cmd; the effort sent is
    F_cmd plus the joint's Coulomb friction (from the URDF). Fortress contact messages carry no force
    (D-39), and an ApplyJointForce joint reports its command as effort. The
    impact at first touch is therefore NOT measured; closing at
    close_force_n keeps it small (terminal speed = force / joint damping);
  * pressure and damage: MODELLED (fruit_model Hertz contact, FL-2).
  * the slip rate the controller sees is the simulator's fruit-to-jaw
    relative speed: a stand-in for a tactile slip sensor this rig lacks.
"""
import collections
import csv
import re
import ctypes
import dataclasses
import faulthandler
import gc
import fcntl
import json
import math
import os
import signal
import subprocess
import threading
import time
import tracemalloc

import numpy as np
import yaml
import rclpy
import rclpy.parameter
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy._rclpy_pybind11 import InvalidHandle
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage

from ua_ibvs_perception import fruit_perception as P
from sensor_msgs.msg import CameraInfo, Image
from ua_ibvs_sim import fruit_model as M
from ua_ibvs_sim import gz_services
from ua_ibvs_sim import fruit_bench_world as W
from visual_servo_control import grasp_force as GF

try:
    from ros_gz_interfaces.msg import Contacts
except ImportError:                                      # pragma: no cover
    Contacts = None

SENSOR = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                    history=HistoryPolicy.KEEP_LAST)
CSV_FIELDS = [
    "trial", "seed", "cultivar", "stage", "wet", "accel_level", "accel_cmd_mps2",
    "accel_achieved_mps2", "in_scope", "d_eq_mm", "mass_g", "mu", "strategy",
    "F_required_N", "F_target_N", "F_ceiling_N", "grasp_success", "held", "slipped",
    "dropped", "bruised", "crushed", "slip_m", "slip_events", "peak_force_N",
    "peak_pressure_kPa", "contact_area_mm2", "truncated", "cycle_time_s",
    "final_state", "success", "failure_reason",
    # perception (modes perception / train / grasp_perceived)
    "lighting", "plan_basis", "d_true_eq_mm", "d_est_eq_mm", "size_err_pct",
    "d_est_eq_spheroid_mm", "size_err_spheroid_pct", "stage_pred", "stage_conf", "stage_probs",
    "perception_fail",
    # bench hygiene: evidence that no stray model shared the jaw with this fruit
    "bench_ghosts_removed", "bench_spawn_retries", "bench_foreign_touch",
    # v4: grasp geometry and per-trial resource evidence (Task 3b)
    "roll_deg", "planned_stage", "pad_material", "pad_width_mm", "peak_force_lower_N", "world_trial",
    "res_wall_s", "res_sim_s", "res_gz_rss_mb", "res_mem_avail_mb", "res_procs",
    "res_zombies", "res_gz_threads", "res_bench_rss_mb", "res_spin_invalid", "res_cpu_mhz",
    "res_cpu_governor",
    # Task 7: sim seconds per phase; robot_cycle_s excludes the bench-only
    # steps (spawn/remove/settle), which a real robot does not have
    "t_perceive_s", "t_capture_s", "t_bench_setup_s", "t_approach_s", "t_close_s", "t_lift_s",
    "t_transport_s", "t_dwell_s", "t_release_s", "t_bench_reset_s", "robot_cycle_s",
    "approach_disp_mm", "approach_touch",
    # v5 step 2.5: an infrastructure fault is retried once with the same seed;
    # the written row is the retry, the first outcome is kept here
    "retried", "raw_final_state", "raw_failure_reason",
    # gz service calls made during the trial, by kind (gz_services.CALLS)
    "svc_create", "svc_remove", "svc_set_pose", "svc_other"] + ["f_%s_%s" % (m, k) for m in P.WB_MODES for k in P.FEATURES]
MODES = ("grasp", "perception", "train", "grasp_perceived", "hanging")
BENCH_MODEL = re.compile(r"b[sfp]_\d+")   # bench fruit (static/dynamic) and pedestals
POOL_MODEL = re.compile(r"p[fp]_\d+")     # pooled fruit variants and pedestals (never removed)
POOL_POSE_TOPIC = "/bench/pool/dynamic_pose"   # the world's combined, stamped poses (PoseArray)


class FruitPool:
    """The fruit of one world's trials, exactly (v5 step 2, user decision
    2026-10-21: exact per-world preload). Each trial fruit is its own model
    with its own static pedestal, loaded with the world and parked out of
    view; a trial moves both in (set_pose_vector) and parks them after. No
    per-trial spawn or remove; the next world is the refill. Pure data."""

    def __init__(self, specs, park_x0=1.0, pitch=0.25, combined=False):
        # combined: poses from the world's one dynamic_pose stream, not a
        # per-fruit odometry plugin and topic
        self.combined = combined
        self.var, self.peds, self.slot, self.ped_h = {}, {}, {}, {}
        for j, s in enumerate(specs):
            i = s.name.rsplit("_", 1)[-1]
            v = M.FruitSpec(**dict(s.as_dict(), name="pf_" + i))
            self.var[s.name], self.peds[s.name] = v, "pp_" + i
            self.slot[v.name] = self.slot[self.peds[s.name]] = j
            self.ped_h[self.peds[s.name]] = W.JAW_Z0 - s.r_equatorial_m
        self.order = list(self.var)
        self.park_x0, self.pitch = park_x0, pitch

    def variant(self, s):
        """The preloaded model of trial fruit s (identical but for its name)
        and its pedestal's name."""
        return self.var[s.name], self.peds[s.name]

    def park_fruit(self, name):
        j = self.slot[name]
        return (self.park_x0 + self.pitch * (j % 20), -2.5 + self.pitch * (j // 20),
                [v for v in self.var.values() if v.name == name][0].r_polar_m + 0.002)

    def park_ped(self, name):
        j = self.slot[name]
        return (self.park_x0 + self.pitch * (j % 20), 3.0 + self.pitch * (j // 20),
                self.ped_h[name] / 2.0)

    def odom_topic(self, name):
        return "/bench/pool/%s/odom" % name

    def sdf(self, ped_mu):
        """Models to add to the world: every fruit parked, each with its own
        odometry topic, and its pedestal (static, collision only, as the
        per-trial bp_ one)."""
        out = []
        for k in self.order:
            v = self.var[k]
            x, y, z = self.park_fruit(v.name)
            sdf = M.fruit_sdf(v, plugins="" if self.combined else
                              W.fruit_odom_plugin(topic=self.odom_topic(v.name)))
            body = sdf[sdf.index("<model"):sdf.rindex("</sdf>")]
            out.append(body.replace("<static>", "<pose>%.6f %.6f %.6f 0 0 0</pose><static>"
                                    % (x, y, z), 1))
            n = self.peds[k]
            x, y, z = self.park_ped(n)
            h = self.ped_h[n]
            out.append('<model name="%s"><static>true</static><pose>%.6f %.6f %.6f 0 0 0'
                       '</pose><link name="l"><collision name="c"><geometry><box><size>'
                       '0.02 0.02 %g</size></box></geometry><surface><friction><ode>'
                       '<mu>%g</mu><mu2>%g</mu2></ode></friction></surface>'
                       '</collision></link></model>' % (n, x, y, z, h, ped_mu, ped_mu))
        return "".join(out)

    def bridge_yaml(self):
        """ros_gz_bridge config, one LAZY entry per fruit: only the fruit in
        use (subscribed) streams its 250 Hz odometry into ROS. MEASURED:
        parameter_bridge here declares the global `lazy` parameter but never
        applies it (every topic logs "Lazy 0"), and reads config_file only
        when no topic is given on its command line -- hence its own
        bridge_node process with this file. combined: ONE entry, the world's
        dynamic_pose (Pose_V) as a stamped PoseArray, always bridged."""
        if self.combined:
            return ("- ros_topic_name: %s\n  gz_topic_name: /world/%s/dynamic_pose/info\n"
                    "  ros_type_name: geometry_msgs/msg/PoseArray\n"
                    "  gz_type_name: ignition.msgs.Pose_V\n  direction: GZ_TO_ROS\n"
                    % (POOL_POSE_TOPIC, W.WORLD))
        return "".join(
            "- ros_topic_name: %s\n  gz_topic_name: %s\n  ros_type_name: nav_msgs/msg/Odometry\n"
            "  gz_type_name: ignition.msgs.Odometry\n  direction: GZ_TO_ROS\n  lazy: true\n"
            % (self.odom_topic(self.var[k].name), self.odom_topic(self.var[k].name))
            for k in self.order)


def xacro_urdf():
    """The SIMULATED arm's URDF: potato_arm_sim.urdf.xacro, which adds the
    pads' <gazebo> friction to potato_arm.urdf.xacro. Expanded with the xacro
    defaults except the two the jaw depends on, as bringup.launch.py sets
    them (fingers independent, simple gripper). bringup also passes
    grip_stop_margin:=0.0005, a solver margin on the open limit; the bench
    keeps the default 0, i.e. it opens 0.5 mm less per finger."""
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory("ua_ibvs_sim")
    x = os.path.join(share, "urdf", "potato_arm_sim.urdf.xacro")
    return subprocess.run(
        ["xacro", x, "arm:=potato_arm", "use_mimic:=false", "use_table:=false",
         "gripper_type:=simple",
         "controllers_yaml:=%s" % os.path.join(share, "config", "controllers_potato_arm.yaml")],
        check=True, capture_output=True, text=True).stdout


class Bench(Node):
    #: defaults a subclass (HangBench) or __init__ overrides
    csv_fields = CSV_FIELDS
    mode = "grasp"

    def __init__(self):
        super().__init__("fruit_bench", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", value=True)])
        d = self.declare_parameter
        b = "fruit_bench."
        d(b + "seed", 42)
        d(b + "n_per_cell", 5)
        d(b + "cultivars", ["cherry", "truss_tov"])
        d(b + "stages", list(M.STAGES))
        d(b + "wet", [False, True])
        d(b + "accel_levels.slow", 1.0)
        d(b + "accel_levels.normal", 3.0)
        d(b + "accel_levels.fast", 6.0)
        for k, v in (("vmax_mps", 0.4), ("lift_m", 0.05), ("transport_m", 0.20),
                     ("dwell_s", 1.0), ("control_rate_hz", 100.0), ("settle_s", 0.5),
                     ("open_s", 0.6), ("slip_tol_m", 0.005), ("drop_margin_m", 0.02),
                     ("contact_hold_s", 0.05), ("slip_window_s", 0.05)):
            d(b + k, v)
        d(b + "out_dir", "")
        d(b + "max_trials", 0)            # 0 = the whole sweep
        # Restart the world every K trials (0 = once per lighting, the old
        # behaviour). Fortress never unloads a removed model's systems, so each
        # fruit's OdometryPublisher keeps publishing at POSE_HZ after the fruit
        # is gone; after ~40 trials that load times out spawn/remove calls.
        d(b + "world_recycle_trials", 20)
        # The same for worlds that render the camera (user decision 2026-10-20:
        # 10). v3 faults clustered at positions 18-19 of 20-trial camera chunks.
        d(b + "world_recycle_trials_camera", 10)
        # v6 step C, WORLD STARTS. Each attempt logs into its own timestamped
        # folder under out_dir/worlds (gz server at this verbosity, bridges,
        # ROS logs) instead of overwriting gz_<lighting>.log.
        d(b + "world_logs_per_attempt", True)
        d(b + "gz_verbosity", 3)
        # one world start at a time across ALL shards in this container (a
        # file lock held from launch to ready), at least this far apart
        d(b + "world_start_lock", True)
        d(b + "world_start_lock_path", "/tmp/fruit_bench_world_start.lock")
        d(b + "world_start_gap_s", 5.0)
        # `fastdds shm clean` (zombie FastDDS segments only) before a launch
        d(b + "shm_clean", True)
        # staged readiness (clock -> joint states -> models -> self-test),
        # each with its own wall budget; false = the v5 single 120 s wait
        d(b + "world_start_staged", True)
        d(b + "stage_clock_wall_s", 60.0)
        d(b + "stage_joint_state_wall_s", 30.0)
        d(b + "stage_models_wall_s", 30.0)
        # > 0: only start (to READY) and stop this many worlds, run no trial
        d(b + "world_start_test", 0)
        # > 0 (pool mode, v6 step D b): ONE world runs this many trials by
        # cycling its pool_world_trials preloaded fruit (the same fruit again
        # and again: an infrastructure soak, not a population sample)
        d(b + "pool_cycle_trials", 0)
        # > 0 (v6 step D): tracemalloc, and every N trials log the top
        # allocation growth by source line since the first report
        d(b + "tracemalloc_every", 0)
        # tracemalloc slows the bench enough to change outcomes (stale poses
        # at lift read as slip); this probe costs nothing between reports.
        # > 0: every N trials log RSS, the Python object types that grew
        # since the first report, and RSS after glibc malloc_trim(0), which
        # tells retained-but-free heap (fragmentation) from a leak
        d(b + "mem_probe_every", 0)
        # > 0: cap glibc malloc arenas (mallopt M_ARENA_MAX) at node start.
        # 0 = glibc default (8 x cores). Bench RSS grew in thread arenas, not
        # in Python objects or Fast DDS shared memory (v6 step D)
        d(b + "malloc_arena_max", 0)
        # rate_limited: grasp_force.profile_step, speed change <= a*dt per tick
        # (v4). time: the v1-v3 profile recomputed from elapsed sim time.
        d(b + "motion_profile", "rate_limited")
        # The perception copy of the fruit is visual only (v4): a copy whose
        # removal silently fails can then never be touched by the pads.
        d(b + "perception_visual_only", True)
        # Before every capture, the empty scene must show no object larger
        # than this (px) in front of the backdrop; else BENCH_FAULT + new world.
        # The retracted jaw alone segments as ~48 px, a fruit as ~3500.
        d(b + "empty_scene_check", True)
        d(b + "empty_scene_max_px", 200)
        # Support grasps (Task 1c): adds the wrist-roll joint to the world and
        # lets the planner use grasp_force's 'support' fallback.
        d(b + "support_grasp", False)
        # SIMULATION-ONLY hardware options (user decision 2026-10-20, not a
        # hardware decision): pad material ('' = tomato_biophysics.yaml
        # pad_material_sim) and pad width (0 = the URDF's).
        d(b + "pad_material", "")
        d(b + "pad_width_m", 0.0)
        # Perception scene options (Task 5): grey reference card, white light.
        d(b + "ref_patch", False)
        d(b + "white_light", False)
        # Save every estimator frame (randomised, as the estimator saw it) so
        # classifiers can be compared offline on identical frames.
        d(b + "save_estimator_frames", False)
        # Training frames per (cultivar, stage, lighting); 0 = the perception
        # config's n_train_per_cell (6). More data is a software lever (Task 5).
        d(b + "n_train_per_cell", 0)
        # grasp: plan from the true fruit, no camera (Phase 3).
        # perception: camera only, scores size and ripeness.
        # train: perception on the TRAINING seed; fits and saves the classifier.
        # grasp_perceived: perceive, then plan the grasp from the estimate.
        # hanging: grasp and pick fruit hanging in a scene crop (HangBench).
        d(b + "mode", "grasp")
        # HANGING RIG (v6 step H, user decision 2026-10-21): the bench jaw in
        # greenhouse_harvest.world with the density crop (every anchor,
        # dynamic). Each truss fruit of hang_stages is a target; one world
        # per pass over the targets (picked fruit leave the plant).
        d(b + "hang_scene_world", "greenhouse_harvest.world")
        d(b + "hang_anchors", "fruit_anchors_aoc.yaml")
        d(b + "hang_plant_model", "tomato_plant_aoc")
        d(b + "hang_stages", ["light_red", "red"])
        d(b + "hang_worlds", 3)             # passes over the targets (accel level cycles)
        d(b + "hang_jaw_clear_m", 0.20)     # jaw origin this far above the stem top
        d(b + "hang_carriage_limit_m", 2.5)
        d(b + "hang_park_radius_m", 0.70)   # turns and height changes happen out here
        d(b + "hang_fruit_odom_hz", 250.0)
        d(b + "hang_clearance_m", 0.004)    # support: lower pad this far below the fruit
        d(b + "hang_raise_max_m", 0.015)    # support: raise at most this to touch it
        d(b + "hang_raise_mps", 0.01)
        d(b + "hang_pull_m", 0.10)          # detach motion: at most this far
        d(b + "hang_pull_mps", 0.02)
        # support: every target gets the support grasp (step 5's grasp), from
        # the planner's own _plan_support under the side plan's ceiling.
        # planner: plan_grasp decides (side grasp unless it must decline).
        d(b + "hang_strategy", "planner")
        # arc (user decision 2026-10-26, after smoke3): swing the grasped
        # fruit about its pedicel pivot (the <id>_pax link) in the plane
        # across the tool axis, the wrist roll tracking the swing so the
        # trailing pad pushes the fruit by NORMAL force while the pedicel
        # still carries it radially; up to hang_arc_deg (the pedicel joints
        # stop at 1.5 rad, the knuckle then needs ~0.55 rad more).
        # lift: up and outward at hang_detach_elev_deg on the support pad
        # (smoke3: 91 % of the detach moment at best, fruit rolled out).
        # pull: straight outward, held by friction only (smoke2: slid out).
        # bend_pull (readiness E4 / T3.5 on the rig): straight pull of
        # hang_pull_m, then turn the held fruit SIDEWAYS about the ESTIMATED
        # abscission zone (jaw at close + cultivar.pedicel_lever_m straight
        # up, as the sequencer's bend_pull.az_estimate) by hang_bend_deg
        # (0 = cultivar.detach_bend_rad, 31.8 deg = the report's 32), wrist
        # roll tracking, and hold hang_bend_hold_s (the sequencer's 0.1 s).
        d(b + "hang_detach_motion", "arc")
        d(b + "hang_bend_deg", 0.0)
        d(b + "hang_bend_hold_s", 0.1)
        # T3.5's pedicel twist spring in the hung crop (fruit_field pedicel_twist)
        d(b + "hang_pedicel_twist", False)
        d(b + "hang_detach_elev_deg", 60.0)
        d(b + "hang_arc_deg", 150.0)
        d(b + "hang_arc_side", 1)           # +1 / -1: swing towards carriage +y / -y
        d(b + "hang_push_tol_m", 0.010)     # target pushed further on the approach: a failure
        d(b + "hang_crop_wall_s", 900.0)    # wall budget: crop hung and streams up
        d(b + "lightings", ["sun", "shade", "growlamp"])
        d(b + "model_path", "")           # ripeness model JSON (from mode train)
        d(b + "approach_speed_mps", 0.05)
        # Task 7, two-speed approach: approach_fast_mps until the fruit is
        # within (radius + approach_slow_zone_m) of the jaw centre, then
        # approach_speed_mps. approach_fast_mps <= approach_speed_mps restores
        # the single-speed v3 approach. Fruit displacement and pad contact
        # during the approach are recorded (approach_disp_mm, approach_touch).
        d(b + "approach_fast_mps", 0.15)
        d(b + "approach_slow_zone_m", 0.03)
        # Task 7 / 3b: perceive the grasp fruit itself, on its collision-only
        # (invisible) pedestal, instead of a separate static copy that is
        # spawned and removed first. Two fewer service calls per trial and no
        # perception copy to leave behind. false = the v3 separate copy.
        d(b + "perceive_grasp_fruit", True)
        # Whether the planner knows the skin is wet: truth (a wetness sensor
        # or schedule tells it), always (assume wet), never.
        d(b + "assume_wet", "truth")
        # v5 step 3, friction robustness: the TRUE pad-skin mu of every WET
        # fruit the simulator spawns. The planner is not told: it still plans
        # from the table (prior or measured), which is the point -- a wrong
        # prior. 0.0 = off (the table value is the truth, as before).
        d(b + "mu_wet_true", 0.0)
        # MEASURED (fruit_v4_ab c3_pad12, shard 0, one growlamp world): the
        # fruit's stamped pose stream never arrived; all 10 grasps there HELD
        # but were scored "dropped: fruit 1e9 m from jaw" (no data), i.e. a
        # bench fault reported as a slip/drop of the policy. Require the
        # stream after the spawn and at scoring; missing = BENCH_FAULT and a
        # new world. false = v4 behaviour.
        d(b + "require_fruit_pose", True)
        # v5 step 2.5: retry a trial ONCE (same seed, same fruit) when its
        # outcome was an infrastructure fault (BENCH_FAULT / SPAWN_FAILED /
        # a "BENCH FAULT" reason), after a new world if one is needed. The
        # report shows both the retried (headline) and the raw outcome.
        # false = v4 (the fault is the result).
        d(b + "retry_infra_faults", True)
        # v5 step 2, FRUIT POOL (user decision 2026-10-21: exact per-world
        # preload; the quantised pool was measured infeasible -- each parked
        # fruit's 250 Hz odometry costs ~1 % sim speed, 60 -> 0.40x, and
        # Fortress 6.18 cannot change size, mass or friction at runtime).
        # Each world loads exactly the fruit of its next pool_world_trials
        # trials, parked out of view with their pedestals; a trial moves its
        # fruit in (set_pose_vector) and parks it after. No per-trial spawn
        # or remove; each fruit's odometry topic is on a LAZY bridge,
        # subscribed only while in use. false = per-trial spawn (kept for
        # comparison, capped by world_recycle_trials). v6 step E: default
        # true; modes that spawn a perception copy (perception, train,
        # grasp_perceived without perceive_grasp_fruit) fall back to spawn.
        d(b + "fruit_pool", True)
        # quantise sizes to a grid (0 = continuous; independent of the pool)
        d(b + "size_step_mm", 0.0)
        # trials (= preloaded fruit) per world; the next world is the refill
        d(b + "pool_world_trials", 10)
        # wait for a parked fruit's first odometry sample before moving it in
        d(b + "pool_stream_timeout_s", 10.0)
        # lazy bridge subscriber check period, ms wall (bridge default 1000)
        d(b + "pool_bridge_heartbeat_ms", 100)
        # where pooled fruit poses come from (brief v6 step B): "combined" =
        # ONE subscription, made at start and never destroyed, to the world's
        # dynamic_pose (SceneBroadcaster at POSE_HZ), bridged once as a
        # stamped PoseArray; each fruit is found by index, mapped per world
        # from its known park position and proven at every placement.
        # "odometry" = the previous per-fruit plugin, topic and subscription.
        d(b + "pool_pose_source", "combined")
        d(b + "pool_place_tol_m", 0.005)
        d(b + "fruit_pose_timeout_s", 2.0)
        d(b + "perception_config", "")    # empty: ua_ibvs_perception share
        d(b + "save_frames", 0)           # save raw rgb/depth of the first N trials
        # aware: the fruit-layer policy. legacy: the pre-fruit-layer squeeze
        # (fixed at the effort limit, no slip response), for the baseline.
        d(b + "grasp_policy", "aware")
        # Run every shard_count-th trial starting at shard_index, so shards in
        # separate gz partitions / ROS domains split one sweep.
        d(b + "shard_index", 0)
        d(b + "shard_count", 1)
        for f in GF.GraspConfig.__dataclass_fields__.values():
            d("grasp_force." + f.name, f.default)
        p = lambda k: self.get_parameter(b + k).value   # noqa: E731
        self.p = p
        if p("malloc_arena_max") > 0:
            ctypes.CDLL("libc.so.6").mallopt(-8, int(p("malloc_arena_max")))  # M_ARENA_MAX
        self.cfg = GF.GraspConfig(**{
            f: self.get_parameter("grasp_force." + f).value
            for f in GF.GraspConfig.__dataclass_fields__})
        self.table = M.load_table()
        self.levels = {k: float(self.get_parameter(b + "accel_levels." + k).value)
                       for k in ("slow", "normal", "fast")}
        out = p("out_dir") or os.path.expanduser(
            "~/potato_arm_runs/fruit_bench_%s" % time.strftime("%Y%m%d_%H%M%S"))
        self.out = out
        os.makedirs(os.path.join(out, "traces"), exist_ok=True)

        self.urdf = xacro_urdf()
        self.jaw = W.jaw_from_urdf(self.urdf)
        f0 = self.jaw["fingers"][0]
        self.pad_w = M.pad_width_from_urdf(self.urdf)
        if p("pad_width_m") > 0.0:
            self.jaw = W.with_pad_width(self.jaw, p("pad_width_m"))
            self.pad_w = p("pad_width_m")
        self.pad_material = (p("pad_material")
                             or self.table["fruit_handling"]["friction"]["pad_material_sim"])
        M.friction(self.table, self.pad_material, False)       # fail now if unknown
        self.support = bool(p("support_grasp"))
        self.pad_half = 0.5 * f0["box"][1]
        # A support grasp rests the fruit on the LOWER pad at its open stop and
        # closes the upper one, which reaches no lower than the jaw centre
        # minus a pad half-thickness: d >= open - 2 half + 2 mm clearance.
        self.support_min_d = f0["upper"] - 2.0 * self.pad_half + 0.002
        self.span, _ = M.jaw_clear_span_from_urdf(self.urdf)
        self.open_pos = f0["upper"]
        self.gz_pid = None
        self.world_trial = 0
        self.need_recycle = ""        # why the current world must be replaced
        self.effort_limit = f0["effort"]
        self.joint_friction = f0["friction"]
        self.mu_floor = float(self.table["contact"]["mu_floor"])
        self.mode = p("mode")
        if self.mode not in MODES:
            raise ValueError("mode %r not in %s" % (self.mode, MODES))
        from ament_index_python.packages import get_package_share_directory as share
        pc = p("perception_config") or os.path.join(
            share("ua_ibvs_perception"), "config", "fruit_perception.yaml")
        doc = yaml.safe_load(open(pc))["/**"]["ros__parameters"]
        self.pcfg, self.lights = doc["fruit_perception"], doc["lighting"]
        # v4 scene options sit beside `lighting` in the same file
        self.pcfg = dict(self.pcfg, ref_patch=doc.get("ref_patch"),
                         white_light=doc.get("white_light"))
        self.gemini = yaml.safe_load(open(os.path.join(
            share("potato_arm_description"), "config", "gemini305.yaml")))["gemini305"]
        self.model = None
        if p("model_path"):
            self.model = P.load_model(open(p("model_path")).read())
            sel = json.load(open(p("model_path").replace(".json", "_selection.json")))
            self.wb, self.size_method = sel["white_balance"], sel["size_method"]
            self.lit = float(sel.get("lit_fraction", 1.0))
            if self.wb == "patch" and not p("ref_patch"):
                raise ValueError("model %s uses the reference card (white_balance patch) "
                                 "but ref_patch is false" % p("model_path"))
        else:
            self.wb, self.size_method, self.lit = "grey", "silhouette", 1.0
        self.leaf_rgb = self.table["leaf"]["rgb"]
        self.frames = {}
        self._lock = threading.Lock()
        self.js = {}
        self.poses = {}
        self.jaw_hist = collections.deque(maxlen=4000)
        self.rel_hist = collections.deque(maxlen=400)
        self.fruit_pending = collections.deque(maxlen=400)
        self.fruit_hist = (None, None)        # latest stamped fruit sample
        # raw pose stream (stamp, arrival sim time, jaw, fruit - jaw) for the
        # per-trial poses_*.csv: the evidence behind accel_achieved and slip
        self.pose_log = collections.deque(maxlen=4000)
        self.current_fruit = None
        self.touch = {"pad_l": (None, -1e9), "pad_r": (None, -1e9)}
        self.foreign = set()        # bench models touched that are not the current fruit
        self.touch_seen = None      # pads that touched the fruit during the approach
        self.retry_raw = {}         # trial idx -> first (faulted) row, while retried
        self.retry_pending = None   # trial to retry first in the next world
        self.pooled = bool(p("fruit_pool"))
        if self.pooled and (self.mode in ("perception", "train", "hanging")
                            or (self.mode == "grasp_perceived"
                                and not p("perceive_grasp_fruit"))):
            # those paths still spawn a perception copy, and pool mode does
            # not sweep for ghosts
            self.pooled = False
            self.get_logger().info(
                "bench: fruit_pool off for mode %s (perceive_grasp_fruit %s): this mode "
                "spawns a perception copy or uses the scene's own fruit"
                % (self.mode, p("perceive_grasp_fruit")))
        self.pool_in_use, self.pool_ped = (None, None), None
        self.pool = None            # FruitPool of the current world
        self.pool_sub = None        # odometry subscription of the variant in use
        self.pool_combined = self.pooled and p("pool_pose_source") == "combined"
        if self.pooled and p("pool_pose_source") not in ("combined", "odometry"):
            raise ValueError("pool_pose_source must be combined or odometry, not %r"
                             % p("pool_pose_source"))
        self.pool_idx = {}          # pooled fruit -> index in the combined PoseArray (per world)
        self.pool_msg = None        # (stamp, last combined PoseArray)
        self.spawn_retries = 0
        self.spin_invalid = 0       # messages of destroyed subscriptions skipped (_spin)
        m = "/model/%s/joint/%%s/%%s" % W.JAW
        self.pub = {j: self.create_publisher(Float64, m % (j, "cmd_force"), 10)
                    for j in W.FINGER_JOINTS}
        self.pub.update({j: self.create_publisher(Float64, m % (j, "cmd_vel"), 10)
                         for j in ("carriage_x", "carriage_z")})
        if self.support:
            self.pub[W.ROLL_JOINT] = self.create_publisher(Float64, W.roll_cmd_topic(), 10)
        self.create_subscription(JointState, "/world/%s/model/%s/joint_state"
                                 % (W.WORLD, W.JAW), self._on_js, SENSOR)
        if not self.pooled and self.mode != "hanging":
            # unstamped, all models: in pool mode it would carry every parked
            # variant (MEASURED: rclpy decodes 400 transforms in 46 ms) and is
            # not needed -- the variant in use has its own stamped stream
            self.create_subscription(TFMessage, "/world/%s/dynamic_pose/info" % W.WORLD,
                                     self._on_pose, SENSOR)
        if self.pool_combined:
            self.create_subscription(PoseArray, POOL_POSE_TOPIC, self._on_pool_poses, SENSOR)
        self.create_subscription(TFMessage, W.JAW_POSE_TOPIC, self._on_jaw_pose, SENSOR)
        self.create_subscription(Odometry, W.FRUIT_ODOM_TOPIC, self._on_fruit_odom, SENSOR)
        cam = W.CAMERA_TOPIC
        self.create_subscription(Image, cam + "/image", lambda m: self._on_frame("rgb", m), SENSOR)
        self.create_subscription(Image, cam + "/depth_image",
                                 lambda m: self._on_frame("depth", m), SENSOR)
        self.create_subscription(CameraInfo, cam + "/camera_info",
                                 lambda m: self._on_frame("info", m), SENSOR)
        for pad in ("pad_l", "pad_r"):
            self.create_subscription(Contacts, W.contact_topics()[pad],
                                     (lambda msg, k=pad: self._on_contact(k, msg)), SENSOR)

    # ------------------------------------------------------------ inputs
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_js(self, msg):
        with self._lock:
            for i, n in enumerate(msg.name):
                self.js[n] = (msg.position[i], msg.velocity[i] if msg.velocity else 0.0)

    def _on_pose(self, msg):
        """Unstamped poses of every model (the bridged TFMessage has zero
        stamps): presence and last position only, never rates."""
        with self._lock:
            for tr in msg.transforms:
                v = tr.transform.translation
                self.poses[tr.child_frame_id.split("::")[-1]] = np.array([v.x, v.y, v.z])

    def _on_pool_poses(self, msg):
        """The world's combined poses, SIM-STAMPED; the current pooled fruit's
        entry joins the fruit stream exactly as its odometry did."""
        st = msg.header.stamp
        t = st.sec + st.nanosec * 1e-9
        if t > self.now() + 0.5:
            return                      # late message from the previous world
        with self._lock:
            self.pool_msg = (t, msg)
            i = self.pool_idx.get(self.current_fruit)
            if i is None or i >= len(msg.poses):
                return
            v = msg.poses[i].position
            self.fruit_pending.append((t, np.array([v.x, v.y, v.z])))
            self._join()

    def pool_map(self):
        """Index of each pooled fruit in the combined PoseArray, from its park
        position (0.25 m apart, so unambiguous); the order is fixed for the
        world because nothing is created or removed in it. None, or why not."""
        t0 = self.now()
        while self.now() - t0 < self.p("pool_stream_timeout_s"):
            with self._lock:
                pm = self.pool_msg
            if pm is not None and 0.0 < pm[0] <= self.now() + 0.05:
                break
            self.sleep_sim(0.05)
        else:
            return "no combined pose stream within %.1f s sim" % self.p("pool_stream_timeout_s")
        xy = np.array([[q.position.x, q.position.y] for q in pm[1].poses])
        idx = {}
        for v in self.pool.var.values():
            d = np.linalg.norm(xy - np.array(self.pool.park_fruit(v.name)[:2]), axis=1)
            near = np.nonzero(d < 0.02)[0]
            if len(near) == 0:
                return ("pooled %s not found at its park %s in the combined poses (nearest "
                        "%.3f m > 0.020 m)" % (v.name, self.pool.park_fruit(v.name)[:2], d.min()))
            idx[v.name] = int(near[0])     # its model entry; its link entry follows later
        with self._lock:
            self.pool_idx = idx
        return None

    def _on_jaw_pose(self, msg):
        """Jaw centre in the world, SIM-STAMPED (fruit_bench_world.JAW_POSE_TOPIC).
        Link poses are relative to the jaw model, which sits at (0, 0, JAW_Z0)."""
        for tr in msg.transforms:
            # the bridge writes Gazebo's "jaw::jaw_center_link" as "jaw/jaw_center_link"
            if re.split("::|/", tr.child_frame_id)[-1] != "jaw_center_link":
                continue
            st, v = tr.header.stamp, tr.transform.translation
            t = st.sec + st.nanosec * 1e-9
            jw = np.array([v.x, v.y, v.z + W.JAW_Z0])
            with self._lock:
                if self.jaw_hist and t <= self.jaw_hist[-1][0]:
                    return                       # duplicate or out of order
                self.jaw_hist.append((t, jw))
                self._join()
            return

    def _on_fruit_odom(self, msg):
        """Fruit world pose, SIM-STAMPED; only the current fruit's samples."""
        if re.split("::|/", msg.child_frame_id)[0] != self.current_fruit:
            return
        st, v = msg.header.stamp, msg.pose.pose.position
        with self._lock:
            self.fruit_pending.append((st.sec + st.nanosec * 1e-9, np.array([v.x, v.y, v.z])))
            self._join()

    def _join(self):
        """Fruit samples -> fruit-minus-jaw, with the jaw INTERPOLATED to each
        fruit stamp (both 250 Hz, different phase). Held until a later jaw
        sample brackets it. Caller holds the lock."""
        if len(self.jaw_hist) < 2:
            return
        tj1 = self.jaw_hist[-1][0]
        while self.fruit_pending and self.fruit_pending[0][0] <= tj1:
            t, fp = self.fruit_pending.popleft()
            if t < self.jaw_hist[0][0]:
                continue
            k = len(self.jaw_hist) - 1
            while k > 0 and self.jaw_hist[k - 1][0] > t:
                k -= 1
            (ta, ja), (tb, jb) = self.jaw_hist[k - 1], self.jaw_hist[k]
            jw = ja + (jb - ja) * ((t - ta) / (tb - ta) if tb > ta else 0.0)
            self.fruit_hist = (t, fp)
            self.rel_hist.append((t, fp - jw))
            self.pose_log.append((t, self.now(), jw, fp - jw))

    def _on_contact(self, pad, msg):
        for c in msg.contacts:
            for e in (c.collision1.name, c.collision2.name):
                model = e.split("::")[0]
                if ((BENCH_MODEL.fullmatch(model) or POOL_MODEL.fullmatch(model))
                        and model != self.current_fruit):
                    self.foreign.add(model)
                if model == self.current_fruit:
                    self.touch[pad] = (model, self.now())
                    if self.touch_seen is not None:
                        self.touch_seen.add(pad)
                    return

    def _on_frame(self, kind, msg):
        st = msg.header.stamp
        with self._lock:
            self.frames[kind] = (st.sec + st.nanosec * 1e-9, msg)

    def wait_frame(self, after_t, timeout_s=10.0):
        """(rgb [0,1] HxWx3, depth m HxW, K) from frames stamped after after_t,
        colour and depth co-stamped. None on timeout (sim seconds)."""
        t_end = self.now() + timeout_s
        while rclpy.ok() and self.now() < t_end:
            with self._lock:
                f = dict(self.frames)
            if all(k in f for k in ("rgb", "depth", "info")):
                (tr, r), (td, dmsg), (_, info) = f["rgb"], f["depth"], f["info"]
                if tr > after_t and abs(tr - td) < 1e-6:
                    rgb = np.frombuffer(r.data, np.uint8).reshape(r.height, r.width, 3) / 255.0
                    dep = np.frombuffer(dmsg.data, np.float32).reshape(
                        dmsg.height, dmsg.width).astype(float)
                    dep[~np.isfinite(dep)] = np.nan
                    k = info.k
                    return rgb, dep, (k[0], k[4], k[2], k[5])
            time.sleep(0.01)
        return None

    def move_carriage_x(self, x_target, speed, timeout_s=10.0, slow_from_x=None,
                        slow_speed=None):
        """P move on the stamped pose, |v| <= speed; with slow_from_x, |v| <=
        slow_speed once x >= slow_from_x (two-speed approach in ONE move, so
        the fast leg does not creep into an intermediate stop)."""
        dt = 1.0 / self.p("control_rate_hz")
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < timeout_s:
            x = self.carriage_pos()[0]
            err = x_target - x
            if abs(err) < 5e-4:
                break
            lim = slow_speed if slow_from_x is not None and x >= slow_from_x else speed
            self.vel(float(np.clip(5.0 * err, -lim, lim)), 0.0)
            self.sleep_sim(dt)
        self.vel(0.0, 0.0)

    # ------------------------------------------------------- scene hygiene
    # `ign service` reports a TIMED-OUT request as success and the server may
    # serve it later (gz_services.TIMED_OUT). MEASURED in the first full suite
    # (results/fruit_suite_seed42_v1): every unremovable bs_ model was a
    # PERCEPTION_FAILED trial and every unremovable bf_ a NO_CONTACT one, with
    # truss fingers stalling at cherry width on a ghost from an earlier trial.
    # So spawns are strict and confirmed, removes are confirmed, and every
    # trial starts from a scene with no bench model in it.
    def bench_models(self):
        ok, out = gz_services.call("/world/%s/scene/info" % W.WORLD, "ignition.msgs.Empty",
                                   "ignition.msgs.Scene", "", 10000, strict=True)
        if not ok:
            return None
        return sorted(set(m for m in re.findall(r'\bname:\s*"([^"]*)"', out)
                          if BENCH_MODEL.fullmatch(m)))

    def sweep(self):
        """Remove every bench model left in the scene. (names removed, None) or
        (None, why) when a clean jaw cannot be proven: a trial run beside a
        ghost measures the ghost, so the caller records a BENCH_FAULT instead.
        Pool mode spawns no bench model, and every variant was PROVEN parked
        after its last use (pool_park), so there is nothing to sweep."""
        if self.pooled:
            return [], None
        for _ in range(3):
            names = self.bench_models()
            if names is not None:
                break
        else:
            return None, "/scene/info unreadable 3 times; cannot prove a clean jaw"
        for n in names:
            ok, why = gz_services.remove_confirmed(W.WORLD, n, 15.0)
            if not ok:
                self.need_recycle = "stray model %s will not go" % n
                return None, "stray model %s will not go: %s" % (n, why)
        if names:
            self.get_logger().warn("bench: removed %d stray model(s) %s" % (len(names), names))
        return names, None

    def spawn(self, name, sdf, x=0.0, y=0.0, z=0.0, tries=2):
        """Strict spawn confirmed by the scene. (ok, why, retries). A failed try
        is removed (confirmed) before the next, in case it lands late."""
        why = ""
        for k in range(tries):
            ok, why = gz_services.spawn_sdf(W.WORLD, name, sdf, x=x, y=y, z=z, strict=True)
            if ok:
                t_end = time.monotonic() + 15.0
                while time.monotonic() < t_end:
                    if gz_services.model_present(W.WORLD, name, timeout_ms=5000):
                        return True, "", k
                    time.sleep(0.1)
                why = "spawn accepted but %s not in the scene after 15 s wall" % name
            gz_services.remove_confirmed(W.WORLD, name, 15.0)
        return False, why, tries - 1

    def jaw_open_fault(self):
        """None if both fingers are open, else why. MEASURED (fruit_check_v2_truss):
        in 2 of 12 freshly started worlds the right finger sat at 0.000 m from
        the first tick while the left opened; every trial there was a NO_CONTACT
        that said nothing about the fruit."""
        (pl, _), (pr, _), _, _ = self.finger_state()
        lim = self.open_pos - self.cfg.open_tolerance_m
        if min(pl, pr) >= lim:
            return None
        return ("jaw did not open: fingers at %.4f, %.4f m < %.4f m after an open command"
                % (pl, pr, lim))

    def jaw_selftest(self, timeout_s=5.0):
        """Open the empty jaw and require both fingers to reach the open stop;
        with the roll joint, also roll it out and back. MEASURED (fruit_v4_ab
        c4_support, shard 3 sun world): the roll joint stayed at 0 rad on
        every command for that world's first two support grasps (BENCH_FAULT),
        then worked after the planned recycle -- the same fresh-world
        controller fault as the jaw one above, so it is caught here instead."""
        t0 = self.now()
        why = self.jaw_open_fault()
        while self.now() - t0 < timeout_s:
            self.efforts(self.cfg.open_force_n, self.cfg.open_force_n)
            self.sleep_sim(0.1)
            why = self.jaw_open_fault()
            if why is None:
                break
        if why is None and W.ROLL_JOINT in self.pub:
            tr = self.now()
            why = self.roll_to(10.0) or self.roll_to(0.0)
            if why is None:
                self.get_logger().info("bench: self-test: jaw open, roll 10 deg and back in "
                                       "%.2f s sim" % (self.now() - tr))
        return why

    def open_and_spawn(self, idx, spec, jc, support):
        """Open the jaw (proven), then spawn the pedestal (not for a support
        grasp) and the dynamic grasp fruit at jc, and let it settle.
        (ok, why); a failed spawn is removed (confirmed) here."""
        name = spec.name
        self.efforts(self.cfg.open_force_n, self.cfg.open_force_n)
        self.sleep_sim(self.p("open_s"))
        why = self.jaw_open_fault()
        if why:
            return False, "bench: " + why
        if self.pooled:
            return self.pool_place(spec, jc, support)
        ok, why, k = True, "", 0
        if not support:
            ped_h = W.JAW_Z0 - spec.r_equatorial_m
            ped = ('<?xml version="1.0"?><sdf version="1.8"><model name="bp_%d"><static>true'
                   '</static><link name="l"><collision name="c"><geometry><box><size>0.02 0.02 %g'
                   '</size></box></geometry><surface><friction><ode><mu>%g</mu><mu2>%g</mu2>'
                   '</ode></friction></surface></collision></link></model></sdf>'
                   % (idx, ped_h, self.mu_floor, self.mu_floor))
            ok, why, k = self.spawn("bp_%d" % idx, ped, z=ped_h / 2.0)
            self.spawn_retries += k
        if ok:
            with self._lock:
                self.rel_hist.clear()
                self.fruit_pending.clear()
                self.fruit_hist = (None, None)
            ok, why, k = self.spawn(name, M.fruit_sdf(spec, plugins=W.fruit_odom_plugin()),
                                    x=jc[0], y=jc[1], z=jc[2] + 0.001)
            self.spawn_retries += k
        if not ok:
            self.unspawn(*([name] if support else [name, "bp_%d" % idx]))
            return False, why
        self.sleep_sim(self.p("settle_s"))
        if self.p("require_fruit_pose"):
            t0 = self.now()
            while self.rel_now() is None and self.now() - t0 < self.p("fruit_pose_timeout_s"):
                self.sleep_sim(0.05)
            if self.rel_now() is None:
                self.need_recycle = "no stamped fruit pose"
                self.unspawn(*([name] if support else [name, "bp_%d" % idx]))
                return False, ("bench: no stamped fruit pose within %.1f s sim of the spawn "
                               "(fruit odometry or jaw pose stream missing)"
                               % self.p("fruit_pose_timeout_s"))
        return True, ""

    # ------------------------------------------------------------ fruit pool
    def _pose_vector(self, poses):
        """One set_pose_vector call: [(name, (x, y, z))], identity orientation."""
        req = "pose: [%s]" % ", ".join(
            '{name: "%s", position: {x: %.6f, y: %.6f, z: %.6f}, orientation: {w: 1}}'
            % (n, x, y, z) for n, (x, y, z) in poses)
        return gz_services.call("/world/%s/set_pose_vector" % W.WORLD, "ignition.msgs.Pose_V",
                                "ignition.msgs.Boolean", req, 10000, strict=True)

    def _pool_subscribe(self, name):
        if self.pool_combined:
            return                      # the one combined subscription serves every fruit
        if self.pool_sub is not None:
            self.destroy_subscription(self.pool_sub)
        # its OWN callback group, so a callback in flight when it is
        # destroyed holds up nothing else (see _spin for the other half)
        self.pool_sub = self.create_subscription(
            Odometry, self.pool.odom_topic(name), self._on_fruit_odom, SENSOR,
            callback_group=MutuallyExclusiveCallbackGroup())

    def pool_place(self, spec, jc, support):
        """Move the trial's preloaded fruit (and its pedestal) onto the jaw centre.
        Placement is PROVEN on the variant's own stamped pose. (ok, why)."""
        name = spec.name
        self._pool_subscribe(name)
        with self._lock:
            self.rel_hist.clear()
            self.fruit_pending.clear()
            self.fruit_hist = (None, None)
        # the stream first, while the fruit is still parked: MEASURED
        # (fruit_v5_pool eq_pool, 3 shards, trial 29) the lazy bridge's first
        # sample can miss the 2 s sim placement window
        t0 = self.now()
        while self.fruit_pos(name) is None and self.now() - t0 < self.p("pool_stream_timeout_s"):
            self.sleep_sim(0.05)
        if self.fruit_pos(name) is None:
            self.need_recycle = "no pooled fruit odometry"
            self.pool_in_use = (name, None)
            self.pool_park()
            return False, ("bench: no stamped pose from parked %s within %.1f s sim of its "
                           "subscription" % (name, self.p("pool_stream_timeout_s")))
        with self._lock:
            self.rel_hist.clear()
            self.fruit_pending.clear()
            self.fruit_hist = (None, None)
        poses = [(name, (jc[0], jc[1], jc[2] + 0.001))]
        if not support:
            h = W.JAW_Z0 - spec.r_equatorial_m
            poses.insert(0, (self.pool_ped, (0.0, 0.0, h / 2.0)))
        ok, out = self._pose_vector(poses)
        self.pool_in_use = (name, None if support else self.pool_ped)
        if not ok:
            self.need_recycle = "pool set_pose_vector failed"
            return False, "bench: pool placement of %s failed: %s" % (name, out)
        self.sleep_sim(self.p("settle_s"))
        t0 = self.now()
        while self.rel_now() is None and self.now() - t0 < self.p("fruit_pose_timeout_s"):
            self.sleep_sim(0.05)
        fp = self.fruit_pos(name)
        if self.rel_now() is None or fp is None:
            self.need_recycle = "no stamped fruit pose"
            self.pool_park()
            return False, ("bench: no stamped pose from pooled %s within %.1f s sim of its "
                           "placement" % (name, self.p("fruit_pose_timeout_s")))
        err = float(np.linalg.norm(np.asarray(fp) - jc))
        if err > self.p("pool_place_tol_m"):
            self.need_recycle = "pool fruit misplaced"
            self.pool_park()
            return False, ("bench: pooled %s at %s, %.4f m from the jaw centre > %.4f m after "
                           "placement" % (name, np.round(fp, 4), err, self.p("pool_place_tol_m")))
        return True, ""

    def pool_park(self, timeout_s=3.0):
        """Park the variant in use (and its pedestal) and PROVE it there, at
        rest, on its stamped pose; then release its subscription."""
        name, ped = getattr(self, "pool_in_use", (None, None))
        if name is None:
            return
        poses = [(name, self.pool.park_fruit(name))]
        if ped:
            poses.append((ped, self.pool.park_ped(ped)))
        ok, out = self._pose_vector(poses)
        target = np.array(self.pool.park_fruit(name))
        t0, prev, why = self.now(), None, ""
        while ok and self.now() - t0 < timeout_s:
            self.sleep_sim(0.1)
            fp = self.fruit_pos(name)
            if fp is None:
                continue
            fp = np.asarray(fp)
            if (np.linalg.norm(fp[:2] - target[:2]) < 0.05 and prev is not None
                    and np.linalg.norm(fp - prev) < 1e-4):     # < 1 mm/s over 0.1 s
                break
            prev = fp
        else:
            why = out if not ok else "not at rest at its park %s within %.1f s" % (
                np.round(target, 3), timeout_s)
            self.need_recycle = "pooled %s not parked" % name
            self.get_logger().warn("bench: pooled %s not parked: %s" % (name, why))
        self.pool_in_use = (None, None)
        if self.pool_sub is not None:
            self.destroy_subscription(self.pool_sub)
            self.pool_sub = None

    def unspawn(self, *names):
        if self.pooled:
            pool = [n for n in names if POOL_MODEL.fullmatch(n) or n.startswith("bp_")]
            if pool:
                self.pool_park()
            names = [n for n in names if n not in pool]
        for n in names:
            ok, why = gz_services.remove_confirmed(W.WORLD, n, 15.0)
            if not ok:
                self.get_logger().warn("bench: remove %s not confirmed (%s); the next "
                                       "trial's sweep retries" % (n, why))

    def empty_scene_fault(self):
        """None, or why the camera view is not empty (jaw retracted, before
        any fruit is spawned)."""
        if not self.p("empty_scene_check"):
            return None
        # v3: 26 trials ran beside a perception copy whose removal had been
        # CONFIRMED by /scene/info yet stayed in physics and in the render
        # (trial 211 measured the stray fruit, not its own). Prove the view
        # is empty before showing the next fruit.
        # +0.3 s: the render lags scene changes by that much (MEASURED, below)
        f = self.wait_frame(self.now() + 0.3, timeout_s=5.0)
        if f is None:
            return "bench: no camera frame for the empty-scene check"
        px = int(P.segment(f[1], self.pcfg["bg_margin_m"],
                           max_step_m=self.pcfg["max_step_m"]).sum())
        if px > self.p("empty_scene_max_px"):
            self.need_recycle = "stray object in view (%d px)" % px
            return ("bench: empty scene shows an object of %d px > %d px before "
                    "the fruit was spawned" % (px, self.p("empty_scene_max_px")))
        return None

    def perceive(self, idx, spec, rng, pos, spawned=False):
        """Show the fruit to the camera with the jaw retracted; estimate size
        and ripeness. spawned=False: a STATIC copy (no pedestal in view) is
        spawned here and removed afterwards; the grasp respawns it as a
        dynamic body. spawned=True: the grasp fruit is already on its
        (invisible) pedestal and stays there."""
        name = "bs_%05d" % idx
        self.move_carriage_x(-self.pcfg["jaw_retract_m"], 0.3)
        if not spawned:
            why = self.empty_scene_fault()
            if why:
                return None, why
            ok, why, k = self.spawn(name, M.fruit_sdf(
                M.FruitSpec(**dict(spec.as_dict(), name=name)), static=True,
                collision=not self.p("perception_visual_only")),
                x=pos[0], y=pos[1], z=pos[2])
            self.spawn_retries += k
            if not ok:
                return None, "spawn: %s" % why
        # THE RENDER SCENE LAGS THE SPAWN. MEASURED: a frame stamped 0.3 s
        # after the spawn reply still showed no fruit, so the nearest object
        # was the retracted jaw and the "fruit" mask was 48 px of pad. So:
        # wait for the entity to exist, then for two consecutive frames whose
        # fruit masks agree to 2 %.
        t_end = self.now() + 10.0
        fr, prev_px, t_after = None, None, self.now()
        t_cap = self.now()
        while self.now() < t_end:
            f = self.wait_frame(t_after, timeout_s=max(0.1, t_end - self.now()))
            if f is None:
                break
            with self._lock:
                t_after = self.frames["rgb"][0]
            px = int(P.segment(f[1], self.pcfg["bg_margin_m"],
                               max_step_m=self.pcfg["max_step_m"]).sum())
            if prev_px and px > 50 and abs(px - prev_px) <= 0.02 * prev_px:
                fr = f
                break
            prev_px = px
        self.capture_s = self.now() - t_cap      # robot time: wait for a stable frame
        if not spawned:
            self.unspawn(name)
        if fr is None:
            return None, "no stable fruit frame within 10 s sim (last mask %s px)" % prev_px
        rgb, dep, K = fr
        if idx < self.p("save_frames"):
            os.makedirs(os.path.join(self.out, "frames"), exist_ok=True)
            np.savez_compressed(os.path.join(self.out, "frames", "trial_%04d.npz" % idx),
                                rgb=rgb, depth=dep, K=np.array(K))
        g = self.gemini
        rgb, _ = P.randomise_camera(rgb, rng, tuple(self.pcfg["exposure_range"]),
                                    tuple(self.pcfg["wb_range"]),
                                    g["sim"]["color_noise_stddev"])
        dep = P.depth_noise(dep, rng, g["precision"]["rel_error"], g["precision"]["at_range_m"],
                            g["precision"]["at_width_px"], dep.shape[1])
        patch = None
        if self.p("ref_patch"):
            rp = self.pcfg["ref_patch"]
            patch = (P.patch_box(K, self.patch_centre_cam(), rp["size_m"]), rp["albedo_rgb"])
        if self.mode == "train" or self.p("save_estimator_frames"):
            # The exact frame the estimator sees, so feature choices can be
            # selected offline on the TRAINING split without re-rendering.
            os.makedirs(os.path.join(self.out, "train_frames"), exist_ok=True)
            np.savez_compressed(os.path.join(self.out, "train_frames", "%05d.npz" % idx),
                                rgb=(rgb * 255).round().astype(np.uint8),
                                depth=dep.astype(np.float32), K=np.array(K),
                                patch_box=np.array(patch[0] if patch else []))
        return P.estimate(rgb, dep, K, self.model, white_balance=self.wb,
                          size_method=self.size_method, bg_margin_m=self.pcfg["bg_margin_m"],
                          max_step_m=self.pcfg["max_step_m"], ref_rgb=self.leaf_rgb,
                          lit_fraction=self.lit,
                          all_features=True, patch=patch)

    def patch_centre_cam(self):
        """The reference card's centre in the camera OPTICAL frame (x right,
        y down, z forward). The bench camera sits at (camera_standoff_m, 0,
        JAW_Z0) looking along world -x (fruit_bench_world.camera_sdf), so
        optical x = world y, y = -world z, z = standoff - world x."""
        x, y, z = self.pcfg["ref_patch"]["position_m"]
        return (y, -z, self.pcfg["camera_standoff_m"] - x)

    # ----------------------------------------------------------- helpers
    def sleep_sim(self, s, stall_wall_s=30.0):
        """Wait s sim seconds. Raises if the node's sim time does not move for
        stall_wall_s wall seconds (a frozen /clock must not hang the shard
        with a velocity still commanded)."""
        t_end = self.now() + s
        t_last, w_last = self.now(), time.monotonic()
        while rclpy.ok() and self.now() < t_end:
            time.sleep(0.002)
            if self.now() != t_last:
                t_last, w_last = self.now(), time.monotonic()
            elif time.monotonic() - w_last > stall_wall_s:
                self.vel(0.0, 0.0)
                faulthandler.dump_traceback(all_threads=True)
                raise RuntimeError("bench: node sim time stuck at %.3f s for %.0f s wall > "
                                   "%.0f s" % (t_last, time.monotonic() - w_last, stall_wall_s))

    def send(self, joint, value):
        self.pub[joint].publish(Float64(data=float(value)))

    def efforts(self, el, er):
        self.send(W.FINGER_JOINTS[0], el)
        self.send(W.FINGER_JOINTS[1], er)

    def vel(self, vx, vz):
        self.cmd_v = (vx, vz)
        self.send("carriage_x", vx)
        self.send("carriage_z", vz)

    def carriage_pos(self):
        """(x, z) of the carriage NOW, from the sim-stamped jaw pose
        extrapolated by the last velocity command over the sample's age
        (capped at 0.1 s). MEASURED (fruit_v4_check_n1, trial 145): closing
        the move on joint_state, which arrives late under load, overshot the
        transport by 39 mm and the lift by 16 mm, and the return loop then
        left the jaw 65 mm high for the next trial (154, NO_CONTACT)."""
        with self._lock:
            last = self.jaw_hist[-1] if self.jaw_hist else None
        if last is None:
            _, _, cx, cz = self.finger_state()
            return cx[0], cz[0]
        t_s, jw = last
        age = min(0.1, max(0.0, self.now() - t_s))
        vx, vz = getattr(self, "cmd_v", (0.0, 0.0))
        return jw[0] + vx * age, jw[2] - W.JAW_Z0 + vz * age

    def home(self, timeout_s=6.0, tol_m=1e-3):
        """Drive the carriage to (0, 0) on the stamped pose. None, or why not."""
        dt = 1.0 / self.p("control_rate_hz")
        t0 = self.now()
        x, z = self.carriage_pos()
        while self.now() - t0 < timeout_s and rclpy.ok() and max(abs(x), abs(z)) > tol_m:
            self.vel(-float(np.clip(5 * x, -0.3, 0.3)), -float(np.clip(5 * z, -0.3, 0.3)))
            self.sleep_sim(dt)
            x, z = self.carriage_pos()
        self.vel(0.0, 0.0)
        if max(abs(x), abs(z)) > tol_m:
            return "carriage not home: x %.4f z %.4f m > %.4f m after %.1f s" % (
                x, z, tol_m, timeout_s)
        return None

    def jaw_pos(self):
        """Latest sim-stamped world position of the jaw centre."""
        with self._lock:
            return self.jaw_hist[-1][1] if self.jaw_hist else None

    def rel_now(self):
        """Latest fruit-minus-jaw, both at the same sim stamp (see _join)."""
        with self._lock:
            return self.rel_hist[-1][1] if self.rel_hist else None

    def slip_rate(self):
        """Fruit-to-jaw relative speed over the last slip_window_s, m/s.

        A window, not a one-sample difference: poses arrive in bursts, and a
        single-interval difference turns that quantisation into speed."""
        w = self.p("slip_window_s")
        with self._lock:
            h = list(self.rel_hist)
        if len(h) < 2 or h[-1][0] - h[0][0] < w:
            return None
        t1, r1 = h[-1]
        t0, r0 = next((s for s in reversed(h) if t1 - s[0] >= w), h[0])
        return float(np.linalg.norm(r1 - r0)) / (t1 - t0)

    def peak_accel(self, t_from):
        """Largest jaw acceleration since t_from, from the pose history:
        velocities and accelerations by differences over slip_window_s."""
        w = self.p("slip_window_s")
        with self._lock:
            h = [(t, p) for t, p in self.jaw_hist if t >= t_from]
        if len(h) < 3:
            return 0.0
        ts = np.array([t for t, _ in h])
        ps = np.array([p for _, p in h])
        grid = np.arange(ts[0], ts[-1], w)
        if len(grid) < 3:
            return 0.0
        pg = np.column_stack([np.interp(grid, ts, ps[:, k]) for k in range(3)])
        v = np.diff(pg, axis=0) / w
        a = np.linalg.norm(np.diff(v, axis=0), axis=1) / w
        return float(a.max())

    def accel_z_now(self):
        """Current vertical jaw acceleration (m/s^2, + up) from the last
        3 slip windows of stamped jaw poses; 0 without enough history."""
        w = self.p("slip_window_s")
        with self._lock:
            h = list(self.jaw_hist)[-60:]
        if len(h) < 3 or h[-1][0] - h[0][0] < 2.0 * w:
            return 0.0
        ts = np.array([t for t, _ in h])
        z = np.array([p[2] for _, p in h])
        g = np.array([ts[-1] - 2 * w, ts[-1] - w, ts[-1]])
        zg = np.interp(g, ts, z)
        return float((zg[2] - 2 * zg[1] + zg[0]) / (w * w))

    def roll_to(self, deg, tol_rad=0.01, timeout_s=5.0):
        """Roll the jaw (support grasps) and wait, in sim time, until the
        joint reports it there. None, or why it did not get there."""
        if W.ROLL_JOINT not in self.pub:
            return None if deg == 0.0 else "support grasp needs support_grasp:=true"
        target = math.radians(deg)
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < timeout_s:
            self.pub[W.ROLL_JOINT].publish(Float64(data=target))
            with self._lock:
                q = self.js.get(W.ROLL_JOINT, (None, 0.0))[0]
            if q is not None and abs(q - target) < tol_rad:
                return None
            self.sleep_sim(0.05)
        return "jaw roll stuck at %s rad, commanded %.3f rad (tol %.3f) after %.1f s" % (
            q, target, tol_rad, timeout_s)

    def lower_finger(self, roll_deg):
        """Index (0 left, 1 right) of the finger that opens DOWNWARD with the
        jaw rolled roll_deg about world x. jaw_center_link is pitched +90 deg
        (fruit_bench_world.world_sdf), so a finger axis (0, a_y, 0) in the jaw
        frame points along world (0, a_y cos r, a_y sin r)."""
        r = math.radians(roll_deg)
        down = [f["axis"][1] * math.sin(r) for f in self.jaw["fingers"]]
        return int(np.argmin(down))

    def resources(self):
        """Per-trial resource evidence (Task 3b): gz server RSS and threads,
        free memory, process and zombie counts in this PID namespace."""
        out = {}
        try:
            st = open("/proc/%d/status" % self.gz_pid).read()
            out["res_gz_rss_mb"] = round(int(re.search(r"VmRSS:\s+(\d+)", st).group(1)) / 1024, 1)
            out["res_gz_threads"] = int(re.search(r"Threads:\s+(\d+)", st).group(1))
        except (OSError, TypeError, AttributeError):
            pass
        try:
            st = open("/proc/self/status").read()
            out["res_bench_rss_mb"] = round(int(re.search(r"VmRSS:\s+(\d+)", st).group(1)) / 1024, 1)
        except (OSError, AttributeError):
            pass
        try:
            # v6 step G: wall time is only meaningful beside the clock it ran at
            f = [int(open("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % c).read())
                 for c in range(os.cpu_count() or 1)]
            out["res_cpu_mhz"] = round(sum(f) / len(f) / 1000.0)
            out["res_cpu_governor"] = open(
                "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
        except (OSError, ValueError, ZeroDivisionError):
            pass
        try:
            mi = open("/proc/meminfo").read()
            out["res_mem_avail_mb"] = int(re.search(r"MemAvailable:\s+(\d+)", mi).group(1)) // 1024
        except (OSError, AttributeError):
            pass
        n = z = 0
        for d in os.listdir("/proc"):
            if d.isdigit():
                n += 1
                try:
                    if open("/proc/%s/stat" % d).read().rsplit(")", 1)[1].split()[0] == "Z":
                        z += 1
                except (OSError, IndexError):
                    pass
        out.update(res_procs=n, res_zombies=z, res_spin_invalid=getattr(self, "spin_invalid", 0))
        return out

    def fruit_pos(self, name):
        with self._lock:
            if name == self.current_fruit and self.fruit_hist[1] is not None:
                return self.fruit_hist[1]
            return self.poses.get(name)

    def contact(self, pad, name):
        n, t = self.touch[pad]
        return n == name and self.now() - t <= self.p("contact_hold_s")

    def finger_state(self):
        with self._lock:
            l = self.js.get(W.FINGER_JOINTS[0], (0.0, 0.0))
            r = self.js.get(W.FINGER_JOINTS[1], (0.0, 0.0))
            cx = self.js.get("carriage_x", (0.0, 0.0))
            cz = self.js.get("carriage_z", (0.0, 0.0))
        return l, r, cx, cz

    # -------------------------------------------------------------- trial
    def _score_perception(self, row, spec, est, why):
        row["d_true_eq_mm"] = round(2e3 * spec.r_equatorial_m, 2)
        if est is None:
            row["perception_fail"] = why
            return
        e = est
        d_est = 2e3 * e["r_equatorial_m"]
        row["d_est_eq_mm"] = round(d_est, 2)
        row["size_err_pct"] = round(100.0 * (d_est - row["d_true_eq_mm"]) / row["d_true_eq_mm"], 2)
        if e.get("spheroid"):
            ds = 2e3 * e["spheroid"][0]
            row["d_est_eq_spheroid_mm"] = round(ds, 2)
            row["size_err_spheroid_pct"] = round(
                100.0 * (ds - row["d_true_eq_mm"]) / row["d_true_eq_mm"], 2)
        if "stage" in e:
            row["stage_pred"], row["stage_conf"] = e["stage"], round(e["confidence"], 4)
            row["stage_probs"] = " ".join("%s=%.4g" % kv for kv in (e.get("stage_probs") or {}).items())
        for m, f in (est.get("features_by_wb") or {}).items():
            for k in P.FEATURES:
                row["f_%s_%s" % (m, k)] = round(f[k], 4) if f and k in f else ""

    def _spec_from_estimate(self, truth, e):
        """The FruitSpec the planner believes, built only from the estimate,
        the known cultivar and the wetness assumption; then made conservative
        when the ripeness confidence is low (grasp_force.conservative_estimate)."""
        stage = e.get("stage") or M.STAGES[-1]       # no model: softest stage
        r_eq, r_pol = e["r_equatorial_m"], e["r_polar_m"]
        rs = self.table["ripeness_stages"][stage]
        mode = self.p("assume_wet")
        wet = truth.wet if mode == "truth" else (mode == "always")
        mu, _ = M.friction(self.table, truth.pad_material, wet)
        F_crush, p_bruise = M.damage_thresholds(self.table, truth.cultivar, stage)
        es = float(self.table["cultivars"][truth.cultivar].get("E_scale", 1.0))
        mass = float(rs["rho"]) * 4.0 / 3.0 * math.pi * r_eq * r_eq * r_pol
        est = M.FruitSpec(
            name=truth.name, cultivar=truth.cultivar, stage=stage, wet=wet,
            pad_material=truth.pad_material, r_equatorial_m=r_eq, r_polar_m=r_pol,
            mass_kg=mass, inertia_diag=(0.0, 0.0, 0.0), E_Pa=float(rs["E_MPa"]) * es * 1e6,
            nu=float(rs["nu"]), mu=mu, rgb=(0, 0, 0), lab=(0, 0, 0),
            F_crush_N=F_crush, p_bruise_Pa=p_bruise)
        return GF.conservative_estimate(self.table, est, e.get("stage_probs") or {},
                                        e.get("confidence", 0.0) if e.get("stage") else 0.0,
                                        self.cfg)

    def run_trial(self, idx, spec, level, a_level, lighting=None, rng=None):
        if self.pooled and M.fits(spec, self.span):
            # the preloaded model of this fruit; from here on the trial's fruit IS it
            spec, self.pool_ped = self.pool.variant(spec)
        name = spec.name
        row = dict(trial=idx, seed=self.p("seed"), cultivar=spec.cultivar,
                   stage=spec.stage, wet=spec.wet, accel_level=level,
                   d_eq_mm=round(2e3 * (spec.r_equatorial_m ** 2 * spec.r_polar_m) ** (1 / 3), 2),
                   mass_g=round(spec.mass_kg * 1e3, 2), mu=round(spec.mu, 4))
        fits = M.fits(spec, self.span)
        row["in_scope"] = fits
        if not fits:
            row.update(final_state="OUT_OF_SCOPE", success="", failure_reason=(
                "equatorial diameter %.1f mm > jaw clear span %.1f mm"
                % (2e3 * spec.r_equatorial_m, self.span * 1e3)))
            return row
        row["lighting"] = lighting or ""
        swept, why = self.sweep()
        if swept is not None:
            # every trial starts from the home pose, PROVEN on the stamped pose
            why_home = self.home()
            if why_home:
                self.need_recycle = why_home
                swept, why = None, why_home
        if swept is None:
            row.update(final_state="BENCH_FAULT", success=False, failure_reason="bench: " + why)
            return row
        row["bench_ghosts_removed"] = len(swept)
        self.spawn_retries = 0
        with self._lock:
            self.current_fruit = name
            self.foreign.clear()
        plan_spec, basis = spec, "ground-truth spec (bench)"
        legacy = self.p("grasp_policy") == "legacy"
        perceived = self.mode in ("perception", "train", "grasp_perceived") and not legacy
        approach = self.mode == "grasp_perceived"
        if legacy and approach:
            self.move_carriage_x(-self.pcfg["jaw_retract_m"], 0.3)
        pre = perceived and approach and self.p("perceive_grasp_fruit")
        ph, t0 = {}, None
        if pre:
            # the grasp fruit is spawned now and shown to the camera on its
            # pedestal; bench setup is timed from here as before
            self.move_carriage_x(-self.pcfg["jaw_retract_m"], 0.3)
            why = self.empty_scene_fault()
            if why:
                row.update(final_state="BENCH_FAULT", success=False, failure_reason=why)
                return row
            t0 = self.now()
            ok, why = self.open_and_spawn(idx, spec, np.array([0.0, 0.0, W.JAW_Z0]), False)
            if not ok:
                row.update(final_state="BENCH_FAULT" if why.startswith("bench:") else
                           "SPAWN_FAILED", success=False, failure_reason=why,
                           bench_spawn_retries=self.spawn_retries)
                return row
            ph["t_bench_setup_s"] = self.now() - t0
        if perceived:
            tp = self.now()
            est, why = self.perceive(idx, spec, rng, (0.0, 0.0, W.JAW_Z0), spawned=pre)
            row["t_perceive_s"] = round(self.now() - tp, 3)
            row["t_capture_s"] = round(getattr(self, "capture_s", 0.0), 3)
            if est is None and why.startswith("bench:"):
                if pre:
                    self.unspawn(name, "bp_%d" % idx)
                row.update(final_state="BENCH_FAULT", success=False, failure_reason=why)
                return row
            self._score_perception(row, spec, est, why)
            row["bench_spawn_retries"] = self.spawn_retries
            if (self.mode != "grasp_perceived" or est is None) and pre:
                self.unspawn(name, "bp_%d" % idx)
            if self.mode != "grasp_perceived" or est is None:
                row.update(final_state="PERCEIVED" if est else "PERCEPTION_FAILED",
                           success="" if self.mode != "grasp_perceived" else False,
                           failure_reason="" if est else "perception: " + why)
                return row
            plan_spec, basis = self._spec_from_estimate(spec, est)
            row["planned_stage"] = plan_spec.stage
            if not M.fits(plan_spec, self.span):
                if pre:
                    self.unspawn(name, "bp_%d" % idx)
                row.update(final_state="DECLINED", success=False, plan_basis=basis,
                           failure_reason="estimated diameter %.1f mm > jaw clear span %.1f mm"
                           % (2e3 * plan_spec.r_equatorial_m, self.span * 1e3))
                return row
        row["plan_basis"] = basis
        if legacy:
            # THE PRE-FRUIT-LAYER GRIPPER: a position-commanded finger saturates at
            # the joint effort limit whatever the fruit (CHANGELOG FL-4), never
            # reacts to slip and never declines. Same fruit, same motion.
            basis = row["plan_basis"] = "legacy: no perception, fixed squeeze"
            plan = GF.GraspPlan(
                "legacy", self.effort_limit, self.effort_limit,
                M.required_grip_force(spec.mass_kg, spec.mu, a_level, self.cfg.safety_factor),
                a_level, "legacy fixed squeeze at the effort limit %.2f N" % self.effort_limit,
                basis)
        else:
            plan = GF.plan_grasp(plan_spec, self.pad_w, self.cfg, self.effort_limit,
                                 accel_mps2=a_level, basis=basis,
                                 support_ok=self.support and
                                 2.0 * plan_spec.r_equatorial_m >= self.support_min_d)
        row.update(roll_deg=plan.roll_deg, strategy=plan.strategy, F_required_N=round(plan.force_required_n, 4),
                   F_target_N=round(plan.force_target_n, 4),
                   F_ceiling_N=round(plan.force_ceiling_n, 4),
                   accel_cmd_mps2=round(min(a_level, plan.accel_mps2), 3))
        support = plan.strategy == "support"
        if pre and (plan.strategy == "decline" or support):
            # a support grasp starts with the fruit on the rolled lower pad
            self.unspawn(name, "bp_%d" % idx)
            pre = False
        if plan.strategy == "decline":
            row.update(final_state="DECLINED", success=False, failure_reason=plan.reason)
            return row

        # open, then spawn the pedestal and the fruit at the jaw centre
        if not pre:
            t0, ph = self.now(), {}
        jc = np.array([0.0, 0.0, W.JAW_Z0])
        lower = None
        if not support and not pre:
            ok, why = self.open_and_spawn(idx, spec, jc, False)
            row["bench_spawn_retries"] = self.spawn_retries
            if not ok:
                row.update(final_state="BENCH_FAULT" if why.startswith("bench:") else
                           "SPAWN_FAILED", success=False, failure_reason=why)
                return row
            ph["t_bench_setup_s"] = self.now() - t0
        if support:
            self.efforts(self.cfg.open_force_n, self.cfg.open_force_n)
            self.sleep_sim(self.p("open_s"))
            why = self.jaw_open_fault()
            if why:
                row.update(final_state="BENCH_FAULT", success=False, failure_reason="bench: " + why)
                return row
            # SUPPORT GRASP: roll the jaw, park it at the fruit, and rest the
            # fruit on the LOWER pad at its open stop (no pedestal). The arm
            # would slide that pad under a hanging fruit; the bench starts with
            # it there. The lower finger is then held open (at its stop) and
            # only the upper one is force-controlled.
            why = self.roll_to(plan.roll_deg)
            if why:
                row.update(final_state="BENCH_FAULT", success=False, failure_reason="bench: " + why)
                return row
            self.move_carriage_x(0.0, 0.3)
            lower = self.lower_finger(plan.roll_deg)
            z_pad = W.JAW_Z0 - (self.open_pos - self.pad_half)
            jc = np.array([0.0, 0.0, z_pad + spec.r_equatorial_m])
            ok, why = self.open_and_spawn(idx, spec, jc, True)
            row["bench_spawn_retries"] = self.spawn_retries
            if not ok:
                self.roll_to(0.0)
                row.update(final_state="SPAWN_FAILED", success=False, failure_reason=why)
                return row
            ph["t_bench_setup_s"] = self.now() - t0
        ta = self.now()
        if approach and not support:
            # APPROACH: the open jaw advances from its retracted pose onto the fruit.
            p0 = self.fruit_pos(name)
            with self._lock:
                self.touch_seen = set()
            fast, slow = self.p("approach_fast_mps"), self.p("approach_speed_mps")
            if fast > slow:
                x_slow = -(spec.r_equatorial_m + self.p("approach_slow_zone_m"))
                self.move_carriage_x(0.0, fast, timeout_s=20.0, slow_from_x=x_slow,
                                     slow_speed=slow)
            else:
                self.move_carriage_x(0.0, slow, timeout_s=20.0)
            p1 = self.fruit_pos(name)
            if p0 is not None and p1 is not None:
                row["approach_disp_mm"] = round(
                    1e3 * float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))), 2)
            with self._lock:
                row["approach_touch"] = " ".join(sorted(self.touch_seen))
                self.touch_seen = None
        ph["t_approach_s"] = self.now() - ta

        cfg = self.cfg
        if legacy:
            cfg = dataclasses.replace(cfg, ramp_rate_n_per_s=1e6, slip_rate_threshold_mps=1e9)
        ctl = GF.GraspController(cfg, self.open_pos, self.joint_friction)
        dm = M.DamageModel(spec, self.pad_w)
        dt = 1.0 / self.p("control_rate_hz")
        trace = []

        peak_lower = [0.0]

        def tick(vx=0.0, vz=0.0):
            t = self.now()
            (pl, vl), (pr, vr), _, _ = self.finger_state()
            slip = self.slip_rate()
            cl, cr = self.contact("pad_l", name), self.contact("pad_r", name)
            el, er = ctl.step(GF.Obs(t, pl, pr, vl, vr, cl, cr, slip))
            if lower == 0:
                el = cfg.open_force_n
            elif lower == 1:
                er = cfg.open_force_n
            self.efforts(el, er)
            self.vel(vx, vz)
            for i, (pad, c) in enumerate((("left", cl), ("right", cr))):
                if c and ctl.F_cmd > 0 and ctl.state not in ("RELEASING", "OPEN"):
                    F = ctl.F_cmd
                    if i == lower:
                        # The lower pad carries the squeeze AND the fruit's weight
                        # plus inertia, m (g + a_z), with a_z MEASURED from the
                        # stamped jaw poses (fruit_model damage on that force).
                        F += spec.mass_kg * max(0.0, GF.G + self.accel_z_now())
                        peak_lower[0] = max(peak_lower[0], F)
                    dm.update(t, pad, F)
            trace.append((t, ctl.state, ctl.F_cmd, cl, cr, slip or 0.0, vx, vz, pl, pr))
            self.sleep_sim(dt)

        tc = self.now()
        ctl.grasp(self.now(), plan)
        while ctl.state in ("CLOSING", "SQUEEZE") and rclpy.ok():
            tick()
        ph["t_close_s"] = self.now() - tc
        with self._lock:
            stray = sorted(self.foreign)
        if stray:
            # v3: grasps beside a stray copy were scored as NO_CONTACT, DROPPED or
            # slip failures of the policy. They measure the bench, not the fruit.
            self.need_recycle = "pads touched stray model(s) %s" % " ".join(stray)
            ctl.release(self.now())
            while ctl.state == "RELEASING" and rclpy.ok():
                tick()
            self.unspawn(*([name] if support else [name, "bp_%d" % idx]))
            self.roll_to(0.0)
            row.update(final_state="BENCH_FAULT", success=False, bench_foreign_touch=" ".join(stray),
                       failure_reason="bench: pads touched stray model(s) %s while closing"
                       % " ".join(stray))
            return row
        row["grasp_success"] = ctl.state == "HOLD"
        rel_hold = None
        a_achieved = 0.0
        t_motion = self.now()
        if ctl.holding:
            rel_hold = self.rel_now()
            a_cmd = row["accel_cmd_mps2"]
            # lift (z) then transport (x)
            for axis, dist in (("z", self.p("lift_m")), ("x", self.p("transport_m"))):
                T = GF.accel_profile_time(dist, a_cmd, self.p("vmax_mps"))
                ts = self.now()
                ph_key = "t_lift_s" if axis == "z" else "t_transport_s"
                if self.p("motion_profile") == "time":
                    # v1-v3: speed from elapsed sim time; a late tick steps it
                    vpk = min(self.p("vmax_mps"), math.sqrt(dist * a_cmd))
                    while self.now() - ts < T and rclpy.ok() and ctl.holding:
                        s_ = self.now() - ts
                        v = min(vpk, a_cmd * s_, a_cmd * max(0.0, T - s_))
                        tick(vx=v if axis == "x" else 0.0, vz=v if axis == "z" else 0.0)
                    ph[ph_key] = self.now() - ts
                    continue
                # v4: closed on the carriage position, <= a*dt per tick
                start = self.carriage_pos()[0 if axis == "x" else 1]
                v, t_prev, dts = 0.0, self.now(), collections.deque([dt], maxlen=10)
                while rclpy.ok() and ctl.holding and self.now() - ts < 3.0 * T + 1.0:
                    dt_last = max(dts)          # brake for the worst recent tick
                    rem = dist - (self.carriage_pos()[0 if axis == "x" else 1] - start)
                    v = GF.profile_step(v, rem, a_cmd, self.p("vmax_mps"), dt, dt_last)
                    if v == 0.0 and rem < 1e-3:
                        break
                    tick(vx=v if axis == "x" else 0.0, vz=v if axis == "z" else 0.0)
                    t_now = self.now()
                    dts.append(max(dt, t_now - t_prev))
                    t_prev = t_now
                ph[ph_key] = self.now() - ts
            a_achieved = self.peak_accel(t_motion)
            td = self.now()
            while self.now() - td < self.p("dwell_s") and rclpy.ok() and ctl.state != "DROPPED":
                tick()
            ph["t_dwell_s"] = self.now() - td
        row["accel_achieved_mps2"] = round(a_achieved, 3)

        # score
        rel = self.rel_now()
        no_pose = rel is None and self.p("require_fruit_pose")
        dist = float(np.linalg.norm(rel)) if rel is not None else 1e9
        if no_pose:
            # no data is not a drop: the outcome was not measured
            dist = 0.0
            self.need_recycle = "no stamped fruit pose"
        dropped = (dist > spec.r_equatorial_m + self.p("drop_margin_m")
                   or ctl.state == "DROPPED") and not no_pose
        slip_m = (float(np.linalg.norm(rel - rel_hold))
                  if rel_hold is not None and rel is not None else float("nan"))
        slipped = bool(rel_hold is not None and slip_m > self.p("slip_tol_m"))
        pk = {k: max((v[k] for v in dm.peak.values()), default=0.0)
              for k in ("force_N", "p_peak_Pa", "area_m2")}
        held = bool(row["grasp_success"] and not dropped)
        row.update(held=held, dropped=bool(dropped), slipped=slipped,
                   slip_m=round(slip_m, 5) if slip_m == slip_m else "",
                   slip_events=ctl.slip_events, bruised=dm.bruised, crushed=dm.crushed,
                   peak_force_N=round(pk["force_N"], 4),
                   peak_pressure_kPa=round(pk["p_peak_Pa"] / 1e3, 2),
                   contact_area_mm2=round(pk["area_m2"] * 1e6, 3),
                   truncated=any(v["truncated"] for v in dm.peak.values()),
                   final_state=ctl.state)
        fail = []
        if not row["grasp_success"]:
            fail.append("grasp: %s (%s)" % (ctl.state, ctl.log[-1][4] if ctl.log else ""))
        if dropped and row["grasp_success"]:
            fail.append("dropped: fruit %.4f m from jaw > r %.4f + %.3f m"
                        % (dist, spec.r_equatorial_m, self.p("drop_margin_m")))
        if slipped and not dropped:
            fail.append("slipped %.4f m > %.4f m" % (slip_m, self.p("slip_tol_m")))
        for e in dm.events:
            fail.append("%s on %s pad: %.4g > %.4g" % (e.kind, e.finger, e.value, e.threshold))
        with self._lock:
            foreign = sorted(self.foreign)
        if foreign:
            fail.append("BENCH FAULT: pads touched stray model(s) %s" % " ".join(foreign))
        if no_pose:
            fail.insert(0, "BENCH FAULT: no stamped fruit pose at scoring; outcome not measured")
            row["final_state"] = "BENCH_FAULT"
        row["success"] = not fail
        row["failure_reason"] = "; ".join(fail)

        row["peak_force_lower_N"] = round(peak_lower[0], 4) if lower is not None else ""
        # release and reset
        tr0 = self.now()
        ctl.release(self.now())
        while ctl.state == "RELEASING" and rclpy.ok():
            tick()
        ph["t_release_s"] = self.now() - tr0
        tb = self.now()
        self.unspawn(*([name] if support else [name, "bp_%d" % idx]))
        if support:
            self.roll_to(0.0)
        with self._lock:
            row["bench_foreign_touch"] = " ".join(sorted(self.foreign))
        why = self.home()
        if why:
            self.need_recycle = why
        self.vel(0.0, 0.0)
        # same span as v3 (bench setup -> reset); with perceive_grasp_fruit the
        # setup comes before perception, whose time is not part of this span
        row["cycle_time_s"] = round(self.now() - t0 - (row.get("t_perceive_s") or 0.0
                                                       if pre else 0.0), 3)
        ph["t_bench_reset_s"] = self.now() - tb      # unspawn + return (return is robot time)
        row.update({k: round(v, 3) for k, v in ph.items()})
        row["robot_cycle_s"] = round(sum(ph.get(k, 0.0) for k in (
            "t_approach_s", "t_close_s", "t_lift_s", "t_transport_s", "t_dwell_s",
            "t_release_s")) + (row.get("t_capture_s") or 0.0), 3)
        with open(os.path.join(self.out, "traces", "trial_%04d.csv" % idx), "w",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "state", "F_cmd_N", "contact_l", "contact_r",
                        "slip_rate_mps", "vx", "vz", "pos_l", "pos_r"])
            w.writerows(trace)
        with self._lock:
            plog = [e for e in self.pose_log if e[0] >= t0]
        with open(os.path.join(self.out, "traces", "poses_%04d.csv" % idx), "w",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_stamp", "t_arrival", "jaw_x", "jaw_y", "jaw_z",
                        "rel_x", "rel_y", "rel_z"])
            for ts_, ta, jw, rel in plog:
                w.writerow(["%.4f" % ts_, "%.4f" % ta] + ["%.6f" % v for v in jw]
                           + (["%.6f" % v for v in rel] if rel is not None else ["", "", ""]))
        return row

    # -------------------------------------------------------------- sweep
    def plan_trials(self):
        """Every trial of this mode, drawn from ONE seed, in a fixed order.
        perception/train cells: cultivar x stage x lighting (wetness and
        acceleration do not change an image). grasp: cultivar x stage x wet x
        level. grasp_perceived: all five dimensions."""
        p = self.p
        seed = p("seed") + (self.pcfg["train_seed_offset"] if self.mode == "train" else 0)
        n = ((p("n_train_per_cell") or self.pcfg["n_train_per_cell"]) if self.mode == "train"
             else p("n_per_cell"))
        rng = np.random.default_rng(seed)
        vision = self.mode in ("perception", "train")
        lights = p("lightings") if self.mode != "grasp" else [None]
        wets = [False] if vision else [bool(w) for w in p("wet")]
        levels = ["-"] if vision else ["slow", "normal", "fast"]
        out = []
        for cv in p("cultivars"):
            for st in p("stages"):
                for wet in wets:
                    for li in lights:
                        for lvl in levels:
                            for _ in range(n):
                                s = M.sample_fruit(self.table, rng, "bf_%05d" % len(out),
                                                   cv, st, wet=wet,
                                                   pad_material=self.pad_material,
                                                   d_step_mm=p("size_step_mm"))
                                if wet and p("mu_wet_true") > 0.0:
                                    s = dataclasses.replace(s, mu=float(p("mu_wet_true")))
                                out.append(dict(idx=len(out), spec=s, level=lvl, lighting=li))
        if p("max_trials"):
            out = out[:p("max_trials")]
        if p("shard_count") > 1:
            out = [t for t in out if t["idx"] % p("shard_count") == p("shard_index")]
        self.seed_used = seed
        return out

    def _mem_report(self):
        n = self.p("tracemalloc_every")
        if n <= 0:
            return
        if not tracemalloc.is_tracing():
            tracemalloc.start(8)
            self.mem_n, self.mem_base = 0, None
        self.mem_n += 1
        if self.mem_n % n:
            return
        snap = tracemalloc.take_snapshot().filter_traces(
            (tracemalloc.Filter(False, tracemalloc.__file__),))
        if self.mem_base is None:
            self.mem_base = snap
            self.get_logger().info("bench: tracemalloc baseline after %d trials" % self.mem_n)
            return
        top = snap.compare_to(self.mem_base, "traceback")[:8]
        self.get_logger().info("bench: tracemalloc after %d trials, total traced %.1f MB; "
                               "growth since baseline by source:\n%s" % (
                                   self.mem_n, sum(st.size for st in snap.statistics("filename"))
                                   / 1e6, "\n".join(
                                       "  %+.1f kB (%+d blocks) %s" % (
                                           d.size_diff / 1e3, d.count_diff,
                                           " <- ".join("%s:%d" % (f.filename.rsplit("/", 1)[-1],
                                                                  f.lineno)
                                                       for f in d.traceback[:4]))
                                       for d in top)))

    @staticmethod
    def _rss_mb():
        st = open("/proc/self/status").read()
        return int(re.search(r"VmRSS:\s+(\d+)", st).group(1)) / 1024

    def _mem_probe(self):
        n = self.p("mem_probe_every")
        if n <= 0:
            return
        self.probe_n = getattr(self, "probe_n", 0) + 1
        if self.probe_n % n:
            return
        rss0 = self._rss_mb()
        gc.collect()
        types = collections.Counter(type(o).__name__ for o in gc.get_objects())
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        rss1 = self._rss_mb()
        if not hasattr(self, "probe_types"):
            self.probe_types = types
        grew = (types - self.probe_types).most_common(6)
        self.get_logger().info(
            "bench: mem probe after %d trials: rss %.1f MB, after malloc_trim %.1f MB "
            "(%.1f MB free heap returned); gc objects %d; grew since first probe: %s" % (
                self.probe_n, rss0, rss1, rss0 - rss1, sum(types.values()),
                ", ".join("%s +%d" % kv for kv in grew) or "none"))

    @staticmethod
    def infra_fault(row):
        return (row.get("final_state") in ("BENCH_FAULT", "SPAWN_FAILED")
                or "BENCH FAULT" in (row.get("failure_reason") or ""))

    def run_trials(self, trials, writer, fh):
        """Run trials in this world. A trial whose first outcome is an
        infrastructure fault is retried once (retry_infra_faults): at once,
        or -- when the world must be replaced -- held in self.retry_pending
        and run first in the next world. Returns the rows written."""
        rows = []
        q = list(trials)
        while q:
            if not rclpy.ok():
                break
            t = q.pop(0)
            s, lvl = t["spec"], t["level"]
            w0, s0 = time.time(), self.now()
            c0 = collections.Counter(gz_services.CALLS)
            row = self.run_trial(t["idx"], s, lvl, self.levels.get(lvl, 0.0), t["lighting"],
                                 np.random.default_rng([self.seed_used, t["idx"]]))
            row["seed"] = self.seed_used
            self.world_trial += 1
            row.update(world_trial=self.world_trial, res_wall_s=round(time.time() - w0, 2),
                       res_sim_s=round(self.now() - s0, 3), pad_material=self.pad_material,
                       pad_width_mm=round(self.pad_w * 1e3, 2), **self.resources())
            dc = collections.Counter(gz_services.CALLS)
            dc.subtract(c0)
            row.update(svc_create=dc["create"], svc_remove=dc["remove"],
                       svc_set_pose=dc["set_pose"] + dc["set_pose_vector"],
                       svc_other=sum(v for k, v in dc.items() if k not in (
                           "create", "remove", "set_pose", "set_pose_vector")))
            raw = self.retry_raw.pop(t["idx"], None)
            if raw is not None:
                row.update(retried=True, raw_final_state=raw.get("final_state", ""),
                           raw_failure_reason=raw.get("failure_reason", ""))
            elif self.p("retry_infra_faults") and self.infra_fault(row):
                self.retry_raw[t["idx"]] = row
                self.get_logger().warn(
                    "bench: trial %d infrastructure fault (%s: %s); retrying once with the "
                    "same seed%s" % (t["idx"] + 1, row.get("final_state"),
                                     row.get("failure_reason", ""),
                                     " in a new world" if self.need_recycle else ""))
                if self.need_recycle:
                    self.retry_pending = t
                    break
                q.insert(0, t)
                continue
            writer.writerow({k: row.get(k, "") for k in self.csv_fields})
            fh.flush()
            rows.append(row)
            self._mem_report()
            self._mem_probe()
            self.get_logger().info(
                "trial %d %s %s wet=%s %s %s: %s %s%s" % (
                    t["idx"] + 1, s.cultivar, s.stage, s.wet, t["lighting"] or "", lvl,
                    "OK" if row.get("success") else row.get("final_state"),
                    row.get("failure_reason", ""),
                    (" | d %s->%s mm, stage %s (%s)" % (row.get("d_true_eq_mm"),
                     row.get("d_est_eq_mm"), row.get("stage_pred", "-"),
                     row.get("stage_conf", "-"))) if row.get("d_true_eq_mm") else ""))
            if self.need_recycle:
                self.get_logger().warn("bench: replacing the world after trial %d: %s"
                                       % (t["idx"] + 1, self.need_recycle))
                break
        return rows


def fit_ripeness(rows, out_dir, pcfg):
    """Fit and select on the TRAINING rows only. White balance by 5-fold CV
    accuracy, size method by mean |error|. Writes ripeness_model.json and
    ripeness_model_selection.json."""
    good = [r for r in rows if r.get("final_state") == "PERCEIVED"
            and all(r.get("f_%s_L" % m) not in ("", None) for m in pcfg["candidates_white_balance"])]
    rng = np.random.default_rng(0)
    folds = rng.permutation(len(good)) % 5
    cv = {}
    for wb in pcfg["candidates_white_balance"]:
        X = np.array([[r["f_%s_%s" % (wb, k)] for k in P.FEATURES] for r in good], float)
        y = [r["stage"] for r in good]
        hits = 0
        for k in range(5):
            tr, te = folds != k, folds == k
            m = P.RipenessLDA(reg=pcfg["lda_reg"]).fit(X[tr], [y[i] for i in np.nonzero(tr)[0]])
            hits += sum(m.predict(X[i])[0] == y[i] for i in np.nonzero(te)[0])
        cv[wb] = hits / max(1, len(good))
    wb = max(cv, key=cv.get)
    X = np.array([[r["f_%s_%s" % (wb, k)] for k in P.FEATURES] for r in good], float)
    model = P.RipenessLDA(reg=pcfg["lda_reg"]).fit(X, [r["stage"] for r in good])
    err = {"silhouette": np.mean([abs(float(r["size_err_pct"])) for r in good
                                  if r.get("size_err_pct") not in ("", None)]),
           "spheroid": np.mean([abs(float(r["size_err_spheroid_pct"])) for r in good
                                if r.get("size_err_spheroid_pct") not in ("", None)] or [1e9])}
    size_method = min(err, key=err.get)
    path = os.path.join(out_dir, "ripeness_model.json")
    open(path, "w").write(model.to_json())
    json.dump(dict(white_balance=wb, size_method=size_method, n_train=len(good),
                   cv_accuracy={str(k): v for k, v in cv.items()},
                   train_mean_abs_size_err_pct=err), open(path.replace(".json", "_selection.json"), "w"),
              indent=1)
    return path, wb, size_method, cv, err


def _world_dir(bench, tag):
    """This attempt's log folder (or out_dir itself, v5 behaviour)."""
    if not bench.p("world_logs_per_attempt"):
        return bench.out
    bench.world_seq = getattr(bench, "world_seq", 0) + 1
    d = os.path.join(bench.out, "worlds", "%03d_%s_%s" % (
        bench.world_seq, tag, time.strftime("%Y%m%d-%H%M%S")))
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------- hanging rig
FRUIT_RE = re.compile(r"fruit_\d+")
HANG_MOTIONS = ("arc", "lift", "pull", "bend_pull")
HANG_FIELDS = ["target", "hang_R_m", "hang_yaw_deg", "hang_arc_L_mm", "hang_arc_deg_reached",
               "peak_force_push_N", "detach_over_ceiling_N", "approach_disp_mm",
               "neighbour_disp_max_mm", "neighbour_disp_fruit", "neighbour_contact",
               "plant_contact", "pad_under", "pad_under_raise_mm", "pedicel_in_pad_path",
               "detached", "detach_pull_mm", "stem_load_peak_Nm", "stem_load_at_detach_Nm",
               "premature_detach", "failure_class", "t_position_s", "t_raise_s", "t_pull_s",
               "knuckle_bend_peak_deg", "detach_phase", "bend_target_deg", "bend_pivot_lever_mm"]


def plant_axis(scene_xml, model_sdf_xml, plant_model):
    """(x, y, z_base, z_top) of the plant's stem in the world, DERIVED from
    the scene's <include> pose of the plant and the model's own root joint
    and stem collision (the generator bakes the root pose into world_joint;
    the stem is plantation_base's collision cylinder)."""
    import xml.etree.ElementTree as ET
    inc = (0.0, 0.0, 0.0)
    for m in re.finditer(r"<include>(.*?)</include>", scene_xml, re.S):
        if "model://%s<" % plant_model in m.group(1):
            pm = re.search(r"<pose>([^<]+)</pose>", m.group(1))
            if pm:
                inc = tuple(float(v) for v in pm.group(1).split()[:3])
    model = ET.fromstring(model_sdf_xml).find("model")
    root = next(j for j in model.findall("joint") if j.find("parent").text == "world")
    rx, ry, rz = (float(v) for v in root.find("pose").text.split()[:3])
    base = next(l for l in model.findall("link") if l.get("name") == root.find("child").text)
    col = base.find("collision")
    cz = float(col.find("pose").text.split()[2]) if col.find("pose") is not None else 0.0
    length = float(col.find("geometry/cylinder/length").text)
    return (inc[0] + rx, inc[1] + ry, inc[2] + rz, inc[2] + rz + cz + 0.5 * length)


class HangBench(Bench):
    """Support grasp on hanging fruit in the greenhouse density crop (v6
    step H). The jaw's carriage turns about a vertical axis through the
    plant's stem, above the plant, so every truss fruit is approached
    radially from outside the canopy: turn at hang_park_radius_m, descend to
    the fruit's height, advance, grasp, pull outward until the abscission
    knuckle breaks (abscission_node_enhanced), then lift and carry outward as
    on the bench. Positions are in the world frame (the jaw model has no
    rotation); carriage coordinates are the jaw centre in the turned frame.

    What the scene can and cannot show: fruit, the knuckle spheres, the
    truss links that carry collisions and the stem collide with the pads;
    pedicels, leaves and the support wire are visual only, so a pad passing
    through a pedicel is reported from geometry (pedicel_in_pad_path), not
    as a contact."""

    def __init__(self):
        super().__init__()
        from ament_index_python.packages import get_package_share_directory
        p = self.p
        if not self.support:
            raise ValueError("mode hanging needs support_grasp:=true (wrist roll joint)")
        if p("hang_detach_motion") not in HANG_MOTIONS:
            raise ValueError("hang_detach_motion %r not in %s" % (p("hang_detach_motion"),
                                                                HANG_MOTIONS))
        share = get_package_share_directory("ua_ibvs_sim")
        self.scene_path = os.path.join(share, "worlds", p("hang_scene_world"))
        self.anchors_path = os.path.join(share, "config", p("hang_anchors"))
        doc = yaml.safe_load(open(self.anchors_path))
        self.anchors = {a["name"]: a for a in doc["fruit_anchors"]}
        self.hang_meta = doc.get("meta", {})
        ax = plant_axis(open(self.scene_path).read(),
                        open(os.path.join(share, "models", p("hang_plant_model"),
                                          "model.sdf")).read(), p("hang_plant_model"))
        self.origin = np.array([ax[0], ax[1], ax[3] + p("hang_jaw_clear_m")])
        self.stem_axis = ax
        # truss fruit (anchor ids p00_tNN_fNN) carry the abscission knuckle;
        # every one is streamed (targets and their truss neighbours)
        self.truss = sorted(n for n, a in self.anchors.items()
                            if re.search(r"_t\d+_f\d+$", a["id"]))
        self.csv_fields = CSV_FIELDS + HANG_FIELDS
        self.fruit_w = {}            # name -> (sim stamp, world position)
        self.knuckle = {}            # anchor id -> (theta_x, theta_y)
        self.detached = {}           # name -> sim time of the abscission event
        self.field_ready = False
        self.field_specs = {}
        self.hang_touch = {"fruit": set(), "plant": set()}
        self.cmd_v3 = (0.0, 0.0, 0.0)
        m = "/model/%s/joint/%%s/%%s" % W.JAW
        self.pub["carriage_y"] = self.create_publisher(Float64, m % ("carriage_y", "cmd_vel"), 10)
        self.pub[W.YAW_JOINT] = self.create_publisher(Float64, W.yaw_cmd_topic(), 10)
        from rclpy.qos import DurabilityPolicy
        from std_msgs.msg import Bool, String
        for n in self.truss:
            self.create_subscription(Odometry, "/fruit/%s/odom" % n,
                                     (lambda msg, k=n: self._on_hang_odom(k, msg)), SENSOR)
        self.create_subscription(JointState, "/plant/joint_states", self._on_plant_js, SENSOR)
        self.create_subscription(String, "/abscission_node_enhanced/events", self._on_abs_event,
                                 QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, "/fruit_field/ready", self._on_field_ready, latched)
        self.create_subscription(String, "/fruit/specs", self._on_field_specs, latched)
        self.get_logger().info(
            "hanging rig: stem axis (%.4f, %.4f), top z %.3f m (derived from %s); jaw origin "
            "%s; %d truss fruit streamed" % (ax[0], ax[1], ax[3], p("hang_plant_model"),
                                             np.round(self.origin, 4).tolist(), len(self.truss)))

    # ---------------------------------------------------------- inputs
    def _on_jaw_pose(self, msg):
        for tr in msg.transforms:
            if re.split("::|/", tr.child_frame_id)[-1] != "jaw_center_link":
                continue
            st, v = tr.header.stamp, tr.transform.translation
            t = st.sec + st.nanosec * 1e-9
            jw = np.array([v.x, v.y, v.z]) + self.origin
            with self._lock:
                if self.jaw_hist and t <= self.jaw_hist[-1][0]:
                    return
                self.jaw_hist.append((t, jw))
                self._join()
            return

    def _on_hang_odom(self, name, msg):
        st, v = msg.header.stamp, msg.pose.pose.position
        t, pos = st.sec + st.nanosec * 1e-9, np.array([v.x, v.y, v.z])
        with self._lock:
            self.fruit_w[name] = (t, pos)
            if name == self.current_fruit:
                self.fruit_pending.append((t, pos))
                self._join()

    def _on_plant_js(self, msg):
        with self._lock:
            for n, q in zip(msg.name, msg.position):
                for ax, k in (("_abscission_x", 0), ("_abscission_y", 1)):
                    if n.endswith(ax):
                        fid = n[:-len(ax)]
                        th = list(self.knuckle.get(fid, (0.0, 0.0)))
                        th[k] = float(q)
                        self.knuckle[fid] = tuple(th)

    def _on_abs_event(self, msg):
        parts = msg.data.split("|")
        if len(parts) >= 2 and parts[0] == "detach":
            with self._lock:
                self.detached.setdefault(parts[1], self.now())

    def _on_field_ready(self, msg):
        self.field_ready = bool(msg.data)

    def _on_field_specs(self, msg):
        try:
            self.field_specs = {d["name"]: d for d in json.loads(msg.data)}
        except (ValueError, KeyError, TypeError):
            pass

    def _on_contact(self, pad, msg):
        for c in msg.contacts:
            for e in (c.collision1.name, c.collision2.name):
                parts = e.split("::")
                model = parts[0]
                if model == W.JAW:
                    continue
                if model == self.current_fruit:
                    self.touch[pad] = (model, self.now())
                    if self.touch_seen is not None:
                        self.touch_seen.add(pad)
                elif FRUIT_RE.fullmatch(model):
                    self.hang_touch["fruit"].add(model)
                else:
                    self.hang_touch["plant"].add("::".join(parts[:2]))

    # ---------------------------------------------------------- carriage
    def stem_moment(self, name):
        """Bending moment at the target's abscission knuckle, N m: exactly
        abscission_node_enhanced's k_knuckle * hypot(theta_x, theta_y)."""
        with self._lock:
            th = self.knuckle.get(self.anchors[name]["id"])
        if th is None:
            return None
        return float(self.hang_meta["k_knuckle_Nm_per_rad"]) * math.hypot(*th)

    def knuckle_bend(self, name):
        """The target's knuckle bend, rad: hypot(theta_x, theta_y) of its abscission joints."""
        with self._lock:
            th = self.knuckle.get(self.anchors[name]["id"])
        return None if th is None else float(math.hypot(*th))

    def to_carriage(self, pw, yaw):
        """A world point in the carriage frame turned by `yaw`."""
        q = np.asarray(pw, float) - self.origin
        c, s_ = math.cos(yaw), math.sin(yaw)
        return np.array([c * q[0] + s_ * q[1], -s_ * q[0] + c * q[1], q[2]])

    def roll_deg_now(self):
        with self._lock:
            return math.degrees(self.js.get(W.ROLL_JOINT, (0.0, 0.0))[0])

    def yaw_now(self):
        with self._lock:
            return self.js.get(W.YAW_JOINT, (0.0, 0.0))[0]

    def carriage_xyz(self):
        """Jaw centre in the turned carriage frame, extrapolated by the last
        command over the stamped sample's age (as carriage_pos)."""
        with self._lock:
            last = self.jaw_hist[-1] if self.jaw_hist else None
        if last is None:
            return None
        t_s, jw = last
        age = min(0.1, max(0.0, self.now() - t_s))
        q = jw - self.origin
        c, s_ = math.cos(self.yaw_now()), math.sin(self.yaw_now())
        vx, vy, vz = self.cmd_v3
        return np.array([c * q[0] + s_ * q[1] + vx * age, -s_ * q[0] + c * q[1] + vy * age,
                         q[2] + vz * age])

    def carriage_pos(self):
        q = self.carriage_xyz()
        return (0.0, 0.0) if q is None else (float(q[0]), float(q[2]))

    def vel(self, vx, vz):
        self.vel3(vx, 0.0, vz)

    def vel3(self, vx, vy, vz):
        self.cmd_v, self.cmd_v3 = (vx, vz), (vx, vy, vz)
        self.send("carriage_x", vx)
        self.send("carriage_y", vy)
        self.send("carriage_z", vz)

    def move_to(self, target, speed, timeout_s=30.0, slow_from_x=None, slow_speed=None,
                tick=None, tol=5e-4):
        """P move of the jaw centre to carriage `target` (x, y, z), |v| <= speed
        (slow_speed once x >= slow_from_x). tick(vx, vy, vz) replaces the plain
        velocity command when the grasp controller must run. None or why not."""
        dt = 1.0 / self.p("control_rate_hz")
        t0 = self.now()
        target = np.asarray(target, float)
        while rclpy.ok() and self.now() - t0 < timeout_s:
            q = self.carriage_xyz()
            if q is None:
                return "no stamped jaw pose"
            err = target - q
            if np.linalg.norm(err) < tol:
                break
            lim = slow_speed if slow_from_x is not None and q[0] >= slow_from_x else speed
            v = 5.0 * err
            n = np.linalg.norm(v)
            if n > lim:
                v *= lim / n
            if tick:
                tick(*v)
            else:
                self.vel3(*v)
                self.sleep_sim(dt)
        self.vel3(0.0, 0.0, 0.0)
        q = self.carriage_xyz()
        if q is None or np.linalg.norm(target - q) > max(tol, 2e-3):
            return "jaw at %s, not %s, after %.1f s" % (
                None if q is None else np.round(q, 4).tolist(), np.round(target, 4).tolist(),
                timeout_s)
        return None

    def yaw_to(self, rad, tol_rad=0.005, timeout_s=10.0):
        t0 = self.now()
        q = None
        while rclpy.ok() and self.now() - t0 < timeout_s:
            self.pub[W.YAW_JOINT].publish(Float64(data=float(rad)))
            q = self.yaw_now()
            if abs(q - rad) < tol_rad:
                return None
            self.sleep_sim(0.05)
        return "carriage yaw at %s rad, commanded %.3f (tol %.3f) after %.1f s" % (
            q, rad, tol_rad, timeout_s)

    def home(self, timeout_s=20.0, tol_m=1e-3):
        """Park: out to the park radius at the current height, then up to the
        origin's height (above the plant)."""
        q = self.carriage_xyz()
        x_park = -self.p("hang_park_radius_m")
        return (self.move_to((x_park, 0.0, 0.0 if q is None else q[2]), 0.3, timeout_s)
                or self.move_to((x_park, 0.0, 0.0), 0.3, timeout_s))

    def hang_spec(self, name):
        """The FruitSpec fruit_field builds for this anchor (same function and
        inputs: anchor radius/mass/ripeness, wet skin, pad material)."""
        a = self.anchors[name]
        return M.spec_from_anchor(self.table, name, self.hang_meta.get("cultivar", ""),
                                  float(a["radius_m"]), float(a["mass_kg"]),
                                  a.get("ripeness", "red"), wet=True,
                                  pad_material=self.pad_material or None)

    def plan_trials(self):
        stages = list(self.p("hang_stages"))
        targets = [n for n in self.truss if self.anchors[n].get("ripeness") in stages]
        self.trials_per_world = len(targets)
        lv = ("slow", "normal", "fast")
        out = []
        for w in range(self.p("hang_worlds")):
            for n in targets:
                out.append(dict(idx=len(out), spec=self.hang_spec(n), level=lv[w % 3],
                                lighting=None, target=n))
        if self.p("max_trials"):
            out = out[:self.p("max_trials")]
        self.seed_used = self.p("seed")
        return out

    def pedicel_in_pad_path(self, name, x0, x1, z_pad, yaw):
        """Would the upper pad, swept from carriage x0 to x1 at height z_pad,
        pass through the target's pedicel (calyx -> knuckle)? Geometry only:
        the pedicel has no collision here. None if the knuckle is unknown."""
        kn = gz_link_positions(["%s_knuckle" % self.anchors[name]["id"]]).get(
            "%s_knuckle" % self.anchors[name]["id"])
        with self._lock:
            fw = self.fruit_w.get(name)
        if kn is None or fw is None:
            return None
        c, s_ = math.cos(yaw), math.sin(yaw)

        def cf(pw):
            q = np.asarray(pw) - self.origin
            return np.array([c * q[0] + s_ * q[1], -s_ * q[0] + c * q[1], q[2]])
        a, b = cf(fw[1]), cf(kn)
        half_w = 0.5 * self.pad_w + 0.002
        for u in np.linspace(0.0, 1.0, 50):
            pt = a + (b - a) * u
            if (abs(pt[2] - z_pad) <= self.pad_half + 0.002 and abs(pt[1]) <= half_w
                    and min(x0, x1) <= pt[0] <= max(x0, x1) + self.pad_w):
                return True
        return False

    def hang_plan(self, spec, a_level):
        """The grasp plan for a hanging fruit. hang_strategy support: the
        support grasp, planned by grasp_force's own _plan_support under the
        side plan's force ceiling (no limit changed), or a decline saying why;
        planner: plan_grasp as on the bench."""
        p = self.p
        span_ok = 2.0 * spec.r_equatorial_m >= self.support_min_d
        plan = GF.plan_grasp(spec, self.pad_w, self.cfg, self.effort_limit, accel_mps2=a_level,
                             basis="ground-truth spec (hanging rig)", support_ok=span_ok)
        if p("hang_strategy") == "support" and plan.strategy != "support":
            sup, why_s = (GF._plan_support(spec, plan.force_ceiling_n, self.cfg, a_level,
                                           "ground-truth spec (hanging rig)")
                          if span_ok else (None, "fruit d %.1f mm < support minimum %.1f mm" % (
                              2e3 * spec.r_equatorial_m, 1e3 * self.support_min_d)))
            plan = sup if sup is not None else GF.GraspPlan(
                "decline", 0.0, plan.force_ceiling_n, plan.force_required_n, 0.0,
                "support grasp required (hang_strategy support): " + why_s, plan.basis)
        return plan

    # ---------------------------------------------------------- trial
    def run_trial(self, idx, spec, level, a_level, lighting=None, rng=None):
        p = self.p
        name = spec.name
        row = dict(trial=idx, seed=p("seed"), cultivar=spec.cultivar, stage=spec.stage,
                   wet=spec.wet, accel_level=level, target=name,
                   d_eq_mm=round(2e3 * spec.r_equatorial_m, 2),
                   mass_g=round(spec.mass_kg * 1e3, 2), mu=round(spec.mu, 4), lighting="")
        row["in_scope"] = M.fits(spec, self.span)
        if not row["in_scope"]:
            row.update(final_state="OUT_OF_SCOPE", success="", failure_reason=(
                "equatorial diameter %.1f mm > jaw clear span %.1f mm"
                % (2e3 * spec.r_equatorial_m, self.span * 1e3)))
            return row
        fs = self.field_specs.get(name)
        if fs is None or abs(fs["mu"] - spec.mu) > 1e-9 or abs(fs["mass_kg"] - spec.mass_kg) > 1e-12:
            row.update(final_state="BENCH_FAULT", success=False, failure_reason=(
                "bench: fruit_field's spec for %s %s does not match the planner's (mu %.4f, "
                "m %.4f kg)" % (name, "missing" if fs is None else "(mu %.4f, m %.4f kg)"
                                % (fs["mu"], fs["mass_kg"]), spec.mu, spec.mass_kg)))
            return row
        with self._lock:
            fw = self.fruit_w.get(name)
            gone = name in self.detached
        if fw is None or self.now() - fw[0] > 1.0:
            row.update(final_state="BENCH_FAULT", success=False, failure_reason=(
                "bench: no odometry from %s within 1 s sim (last %s)"
                % (name, None if fw is None else round(fw[0], 3))))
            return row
        if gone:
            row.update(final_state="TARGET_GONE", success="", in_scope=False,
                       failure_reason="%s already detached in this world" % name)
            return row
        plan = self.hang_plan(spec, a_level)
        row.update(roll_deg=plan.roll_deg, strategy=plan.strategy,
                   F_required_N=round(plan.force_required_n, 4),
                   F_target_N=round(plan.force_target_n, 4),
                   F_ceiling_N=round(plan.force_ceiling_n, 4),
                   accel_cmd_mps2=round(min(a_level, plan.accel_mps2), 3),
                   plan_basis="ground-truth spec (hanging rig)")
        if plan.strategy == "decline":
            row.update(final_state="DECLINED", success=False, failure_reason=plan.reason,
                       failure_class="declined")
            return row
        support = plan.strategy == "support"
        r = spec.r_equatorial_m
        f0 = fw[1]
        d = f0[:2] - self.origin[:2]
        R = float(np.linalg.norm(d))
        yaw = math.atan2(-d[1], -d[0])
        z_c = f0[2] - self.origin[2]
        if support:
            z_c += -r - p("hang_clearance_m") + (self.open_pos - self.pad_half)
        x_end, x_park = -R, -p("hang_park_radius_m")
        x_start = max(x_park, -(R + self.pcfg["jaw_retract_m"]))
        row.update(hang_R_m=round(R, 4), hang_yaw_deg=round(math.degrees(yaw), 2))
        lim = p("hang_carriage_limit_m")
        if max(abs(z_c), abs(x_park)) > lim - 0.01:
            row.update(final_state="OUT_OF_REACH", success="", in_scope=False,
                       failure_reason="carriage z %.3f / x %.3f m beyond +-%.2f m"
                       % (z_c, x_park, lim))
            return row
        with self._lock:
            self.current_fruit = name
            self.touch = {"pad_l": (None, -1e9), "pad_r": (None, -1e9)}
            self.hang_touch = {"fruit": set(), "plant": set()}
            self.rel_hist.clear()
            self.fruit_pending.clear()
            self.fruit_hist = (None, None)
        t0, ph = self.now(), {}

        def fault(why):
            self.vel3(0.0, 0.0, 0.0)
            self.need_recycle = why
            row.update(final_state="BENCH_FAULT", success=False, failure_reason="bench: " + why)
            return row
        # POSITION: out to the park radius, turn, descend, roll + open, in to x_start
        q = self.carriage_xyz()
        why = (self.move_to((x_park, 0.0, q[2] if q is not None else 0.0), 0.3)
               or self.yaw_to(yaw) or self.move_to((x_park, 0.0, z_c), 0.3))
        if why:
            return fault(why)
        self.efforts(self.cfg.open_force_n, self.cfg.open_force_n)
        why = self.roll_to(plan.roll_deg) if support else None
        self.sleep_sim(p("open_s"))
        why = why or self.jaw_open_fault()
        if why:
            return fault(why)
        why = self.move_to((x_start, 0.0, z_c), 0.3)
        if why:
            return fault(why)
        ph["t_position_s"] = self.now() - t0
        with self._lock:
            base = {n: v[1].copy() for n, v in self.fruit_w.items()}
        ped = (self.pedicel_in_pad_path(name, x_start, x_end,
                                        z_c + (self.open_pos - self.pad_half), yaw)
               if support else None)
        row["pedicel_in_pad_path"] = "" if ped is None else ped
        # APPROACH: radially in, two speeds
        ta = self.now()
        with self._lock:
            self.touch_seen = set()
        fast, slow = p("approach_fast_mps"), p("approach_speed_mps")
        why = self.move_to((x_end, 0.0, z_c), max(fast, slow), timeout_s=40.0,
                           slow_from_x=x_end - (r + p("approach_slow_zone_m")), slow_speed=slow)
        with self._lock:
            row["approach_touch"] = " ".join(sorted(self.touch_seen))
            self.touch_seen = None
            f1 = self.fruit_w.get(name)
        row["approach_disp_mm"] = round(1e3 * float(np.linalg.norm(f1[1] - f0)), 2)
        ph["t_approach_s"] = self.now() - ta
        # a jaw that cannot reach the fruit (stem, neighbours, truss) is an
        # outcome of the scene, not a bench fault
        blocked = why

        cfg = self.cfg
        ctl = GF.GraspController(cfg, self.open_pos, self.joint_friction)
        dm = M.DamageModel(spec, self.pad_w)
        dt = 1.0 / p("control_rate_hz")
        trace = []
        lower = self.lower_finger(plan.roll_deg) if support else None
        peak_lower, stem, peak_push, bend = [0.0], [0.0], [0.0], [0.0]
        arc = {}                     # set while the arc runs: lever L, tangent t

        def tick(vx=0.0, vy=0.0, vz=0.0):
            t = self.now()
            (pl, vl), (pr, vr), _, _ = self.finger_state()
            slip = self.slip_rate()
            cl, cr = self.contact("pad_l", name), self.contact("pad_r", name)
            el, er = ctl.step(GF.Obs(t, pl, pr, vl, vr, cl, cr, slip))
            if lower == 0:
                el = cfg.open_force_n
            elif lower == 1:
                er = cfg.open_force_n
            self.efforts(el, er)
            self.vel3(vx, vy, vz)
            m_ = self.stem_moment(name)
            push = None
            if arc and m_ is not None and name not in self.detached:
                # the trailing pad carries the squeeze plus the push that
                # bends the pedicel, M / L (L: pivot to fruit). The squeeze
                # is capped so squeeze + push stays at the plan's ceiling
                # (arc1/arc2: squeeze at the ceiling PLUS the push bruised
                # every fruit by 0.1-2.6 %); when the push alone leaves less
                # than the close force, the arc stops (detach over ceiling).
                push = trailing_pad(self.jaw, math.radians(self.roll_deg_now()), arc["t"])
                cap = arc_squeeze_cap(plan.force_ceiling_n, cfg.close_force_n, m_, arc["L"])
                if cap is None:
                    arc["over"] = m_ / arc["L"]
                else:
                    ctl.plan = dataclasses.replace(
                        plan, force_ceiling_n=cap, force_target_n=min(plan.force_target_n, cap))
                    ctl.F_cmd = min(ctl.F_cmd, cap)
                    el = min(el, cap) if el > cfg.open_force_n else el
                    er = min(er, cap) if er > cfg.open_force_n else er
                    self.efforts(el, er)
            for i, (pad, c) in enumerate((("left", cl), ("right", cr))):
                if c and ctl.F_cmd > 0 and ctl.state not in ("RELEASING", "OPEN"):
                    F = ctl.F_cmd
                    if i == lower:
                        F += spec.mass_kg * max(0.0, GF.G + self.accel_z_now())
                        peak_lower[0] = max(peak_lower[0], F)
                    if i == push:
                        F += m_ / arc["L"]
                        peak_push[0] = max(peak_push[0], F)
                    dm.update(t, pad, F)
            if m_ is not None and name not in self.detached:
                stem[0] = max(stem[0], m_)
                bend[0] = max(bend[0], self.knuckle_bend(name) or 0.0)
            trace.append((t, ctl.state, ctl.F_cmd, cl, cr, slip or 0.0, vx, vz, pl, pr))
            self.sleep_sim(dt)

        # SUPPORT: raise the lower pad onto the fruit
        tr_ = self.now()
        pad_key = ("pad_l", "pad_r")[lower] if support else None
        if support and not blocked:
            z_top = z_c + p("hang_clearance_m") + p("hang_raise_max_m")
            while rclpy.ok() and not self.contact(pad_key, name):
                q = self.carriage_xyz()
                if q is None or q[2] >= z_top:
                    break
                tick(vz=p("hang_raise_mps"))
            q = self.carriage_xyz()
            row["pad_under"] = self.contact(pad_key, name)
            row["pad_under_raise_mm"] = round(1e3 * (q[2] - z_c), 2) if q is not None else ""
        ph["t_raise_s"] = self.now() - tr_
        with self._lock:
            pre_detached = name in self.detached
        tc = self.now()
        if not blocked:
            ctl.grasp(self.now(), plan)
            while ctl.state in ("CLOSING", "SQUEEZE") and rclpy.ok():
                tick()
        ph["t_close_s"] = self.now() - tc
        row["grasp_success"] = ctl.state == "HOLD"
        # DETACH: lift (up and outward) or pull (outward) until the knuckle breaks
        tp = self.now()
        detached, pull_mm, m_detach = False, 0.0, ""
        elev = (math.radians(p("hang_detach_elev_deg")) if p("hang_detach_motion") == "lift"
                else 0.0)
        u = np.array([-math.cos(elev), 0.0, math.sin(elev)])
        motion = p("hang_detach_motion")

        def gone():
            with self._lock:
                return name in self.detached

        def straight():
            """Pull along u for hang_pull_m (or until detached): (detached, mm)."""
            q_from, ts = self.carriage_xyz(), self.now()
            while rclpy.ok() and ctl.holding and self.now() - ts < 3.0 * p("hang_pull_m") / \
                    p("hang_pull_mps") + 2.0:
                if gone():
                    return True, round(1e3 * float(np.dot(self.carriage_xyz() - q_from, u)), 2)
                if float(np.dot(self.carriage_xyz() - q_from, u)) >= p("hang_pull_m"):
                    break
                v = p("hang_pull_mps") * u
                tick(vx=v[0], vz=v[2])
            return gone(), round(1e3 * float(np.dot(self.carriage_xyz() - q_from, u)), 2)

        def swing(pc, phi_max):
            """Turn the held fruit about the carriage-x axis through pc by
            phi_max, wrist roll tracking: (detached, phi reached, L, over)."""
            q0 = self.carriage_xyz()
            L = float(math.hypot(q0[1] - pc[1], q0[2] - pc[2]))
            th0 = math.atan2(q0[2] - pc[2], q0[1] - pc[1])
            sd, r0 = float(p("hang_arc_side")), float(plan.roll_deg)
            w = p("hang_pull_mps") / max(L, 1e-3)
            ta0, phi, det = self.now(), 0.0, False
            while rclpy.ok() and ctl.holding and phi < phi_max and "over" not in arc:
                if gone():
                    det = True
                    break
                phi = min(phi_max, w * (self.now() - ta0))
                tgt, tan = arc_point(q0, pc, th0, sd * phi)
                arc.update(L=max(L, 1e-3), t=sd * tan)
                self.pub[W.ROLL_JOINT].publish(Float64(data=math.radians(r0) + sd * phi))
                v = 5.0 * (tgt - self.carriage_xyz()) + p("hang_pull_mps") * sd * tan
                n = float(np.linalg.norm(v))
                if n > 2.0 * p("hang_pull_mps"):
                    v *= 2.0 * p("hang_pull_mps") / n
                tick(vx=v[0], vy=v[1], vz=v[2])
            over = arc.get("over")
            arc.clear()
            ctl.plan = plan                  # the full ceiling again once detached
            return det or gone(), phi, L, over

        phase = ""
        if ctl.holding and not pre_detached and motion == "arc":
            pid = self.anchors[name]["id"] + "_pax"
            piv = gz_link_positions([pid]).get(pid)
            if piv is None:
                return fault("pedicel pivot %s not on /world/%s/pose/info" % (pid, W.WORLD))
            detached, phi, L, over = swing(self.to_carriage(piv, yaw),
                                           math.radians(p("hang_arc_deg")))
            phase = "arc" if detached else ""
            row["hang_arc_L_mm"] = round(1e3 * L, 2)
            row["hang_arc_deg_reached"] = round(math.degrees(phi), 1)
            row["detach_over_ceiling_N"] = round(over, 4) if over else ""
            pull_mm = round(1e3 * L * phi, 2)
        elif ctl.holding and not pre_detached and motion == "bend_pull":
            from visual_servo_core import cultivar
            q_close = self.carriage_xyz()
            lever = cultivar.pedicel_lever_m()
            bend_rad = (math.radians(p("hang_bend_deg")) if p("hang_bend_deg") > 0.0
                        else cultivar.detach_bend_rad())
            row.update(bend_target_deg=round(math.degrees(bend_rad), 2),
                       bend_pivot_lever_mm=round(1e3 * lever, 2))
            detached, pull_mm = straight()
            phase = "pull" if detached else ""
            if not detached and ctl.holding:
                pc = q_close + np.array([0.0, 0.0, lever])   # AZ estimate, carriage frame
                detached, phi, L, over = swing(pc, bend_rad)
                phase = "bend" if detached else ""
                row["hang_arc_L_mm"] = round(1e3 * L, 2)
                row["hang_arc_deg_reached"] = round(math.degrees(phi), 1)
                row["detach_over_ceiling_N"] = round(over, 4) if over else ""
                th = self.now()
                while not detached and rclpy.ok() and ctl.holding and \
                        self.now() - th < p("hang_bend_hold_s"):
                    tick()
                    detached = gone()
                    phase = "hold" if detached else ""
        elif ctl.holding and not pre_detached:
            detached, pull_mm = straight()
            phase = motion if detached else ""
        if detached:
            m_detach = round(stem[0], 5)
        row["detach_phase"] = phase
        row["knuckle_bend_peak_deg"] = round(math.degrees(bend[0]), 2)
        ph["t_pull_s"] = self.now() - tp
        row.update(detached=detached or pre_detached, premature_detach=pre_detached,
                   detach_pull_mm=pull_mm, stem_load_peak_Nm=round(stem[0], 5),
                   stem_load_at_detach_Nm=m_detach)
        # LIFT (z) and CARRY outward (-x), as on the bench
        rel_hold, a_achieved, t_motion = None, 0.0, self.now()
        if ctl.holding and detached:
            rel_hold = self.rel_now()
            a_cmd = row["accel_cmd_mps2"]
            for axis, dist, sgn in (("z", p("lift_m"), 1.0), ("x", p("transport_m"), -1.0)):
                T = GF.accel_profile_time(dist, a_cmd, p("vmax_mps"))
                ts = self.now()
                k = 0 if axis == "x" else 2
                start = self.carriage_xyz()[k]
                v, t_prev, dts = 0.0, self.now(), collections.deque([dt], maxlen=10)
                while rclpy.ok() and ctl.holding and self.now() - ts < 3.0 * T + 1.0:
                    rem = dist - sgn * (self.carriage_xyz()[k] - start)
                    v = GF.profile_step(v, rem, a_cmd, p("vmax_mps"), dt, max(dts))
                    if v == 0.0 and rem < 1e-3:
                        break
                    tick(vx=sgn * v if axis == "x" else 0.0, vz=v if axis == "z" else 0.0)
                    t_now = self.now()
                    dts.append(max(dt, t_now - t_prev))
                    t_prev = t_now
                ph["t_lift_s" if axis == "z" else "t_transport_s"] = self.now() - ts
            a_achieved = self.peak_accel(t_motion)
            td = self.now()
            while self.now() - td < p("dwell_s") and rclpy.ok() and ctl.state != "DROPPED":
                tick()
            ph["t_dwell_s"] = self.now() - td
        row["accel_achieved_mps2"] = round(a_achieved, 3)

        # SCORE
        rel = self.rel_now()
        dist = float(np.linalg.norm(rel)) if rel is not None else 1e9
        no_pose = rel is None
        dropped = bool(detached and (dist > r + p("drop_margin_m") or ctl.state == "DROPPED")
                       and not no_pose)
        slip_m = (float(np.linalg.norm(rel - rel_hold))
                  if rel_hold is not None and rel is not None else float("nan"))
        slipped = bool(rel_hold is not None and slip_m > p("slip_tol_m"))
        pk = {k: max((v[k] for v in dm.peak.values()), default=0.0)
              for k in ("force_N", "p_peak_Pa", "area_m2")}
        with self._lock:
            now_w = {n: v[1] for n, v in self.fruit_w.items()}
            nb_fruit = sorted(self.hang_touch["fruit"])
            nb_plant = sorted(self.hang_touch["plant"])
        disp = {n: float(np.linalg.norm(now_w[n] - base[n])) for n in base
                if n != name and n in now_w and n not in self.detached}
        nmax = max(disp.items(), key=lambda kv: kv[1]) if disp else ("", 0.0)
        row.update(held=bool(row["grasp_success"] and detached and not dropped),
                   dropped=dropped, slipped=slipped,
                   slip_m=round(slip_m, 5) if slip_m == slip_m else "",
                   slip_events=ctl.slip_events, bruised=dm.bruised, crushed=dm.crushed,
                   peak_force_N=round(pk["force_N"], 4),
                   peak_pressure_kPa=round(pk["p_peak_Pa"] / 1e3, 2),
                   contact_area_mm2=round(pk["area_m2"] * 1e6, 3),
                   truncated=any(v["truncated"] for v in dm.peak.values()),
                   final_state=ctl.state, neighbour_disp_max_mm=round(1e3 * nmax[1], 2),
                   neighbour_disp_fruit=nmax[0], neighbour_contact=" ".join(nb_fruit),
                   plant_contact=" ".join(nb_plant),
                   peak_force_lower_N=round(peak_lower[0], 4) if lower is not None else "",
                   peak_force_push_N=round(peak_push[0], 4) if peak_push[0] else "")
        fail, cls = [], []
        if blocked:
            cls.append("approach_blocked")
            fail.append("approach blocked: %s (contacts: fruit %s, plant %s)"
                        % (blocked, " ".join(nb_fruit) or "-", " ".join(nb_plant) or "-"))
        if row["approach_disp_mm"] > 1e3 * p("hang_push_tol_m"):
            cls.append("approach_push")
            fail.append("approach pushed the fruit %.1f mm > %.1f mm"
                        % (row["approach_disp_mm"], 1e3 * p("hang_push_tol_m")))
        if support and not blocked and not row.get("pad_under"):
            cls.append("pad_not_under")
            fail.append("lower pad never touched the fruit within %.1f mm of raise"
                        % (1e3 * (p("hang_clearance_m") + p("hang_raise_max_m"))))
        if pre_detached:
            cls.append("premature_detach")
            fail.append("fruit detached before the grasp held")
        if not row["grasp_success"] and not blocked:
            cls.append("no_grasp")
            fail.append("grasp: %s (%s)" % (ctl.state, ctl.log[-1][4] if ctl.log else ""))
        elif row["grasp_success"] and not row["detached"] and row.get("detach_over_ceiling_N"):
            cls.append("detach_over_ceiling")
            fail.append("detach stopped: the push %.3f N would leave less than the close force "
                        "%.3f N under the ceiling %.3f N" % (row["detach_over_ceiling_N"],
                                                              cfg.close_force_n,
                                                              plan.force_ceiling_n))
        elif row["grasp_success"] and not row["detached"]:
            cls.append("not_detached")
            md = float(self.hang_meta["detach_bending_moment_Nm"])
            fail.append("not detached after %.1f mm %s: stem moment peak %.4f N m %s detach "
                        "moment %.4f N m%s" % (
                            pull_mm, p("hang_detach_motion"), stem[0],
                            ">=" if stem[0] >= md else "<", md,
                            " (no abscission event)" if stem[0] >= md else ""))
        if dropped:
            cls.append("dropped")
            fail.append("dropped: fruit %.4f m from jaw > r %.4f + %.3f m"
                        % (dist, r, p("drop_margin_m")))
        if slipped and not dropped:
            cls.append("slipped")
            fail.append("slipped %.4f m > %.4f m" % (slip_m, p("slip_tol_m")))
        for e in dm.events:
            cls.append(e.kind.lower())
            fail.append("%s on %s pad: %.4g > %.4g" % (e.kind, e.finger, e.value, e.threshold))
        if no_pose and detached:
            cls.insert(0, "bench")
            fail.insert(0, "BENCH FAULT: no stamped fruit pose at scoring; outcome not measured")
            row["final_state"] = "BENCH_FAULT"
        row["success"] = not fail
        row["failure_reason"] = "; ".join(fail)
        row["failure_class"] = cls[0] if cls else "ok"
        # RELEASE and park (the fruit falls clear of the plant)
        self.vel3(0.0, 0.0, 0.0)
        tr0 = self.now()
        ctl.release(self.now())
        while ctl.state == "RELEASING" and rclpy.ok():
            tick()
        ph["t_release_s"] = self.now() - tr0
        tb = self.now()
        self.roll_to(0.0)
        q = self.carriage_xyz()
        why = self.move_to((x_park, 0.0, q[2] if q is not None else z_c), 0.3)
        if why:
            self.need_recycle = why
        with self._lock:
            self.current_fruit = None
        row["cycle_time_s"] = round(self.now() - t0, 3)
        ph["t_bench_reset_s"] = self.now() - tb
        row.update({k: round(v, 3) for k, v in ph.items()})
        row["robot_cycle_s"] = round(sum(ph.get(k, 0.0) for k in (
            "t_position_s", "t_approach_s", "t_raise_s", "t_close_s", "t_pull_s", "t_lift_s",
            "t_transport_s", "t_dwell_s", "t_release_s")), 3)
        with open(os.path.join(self.out, "traces", "trial_%04d.csv" % idx), "w",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "state", "F_cmd_N", "contact_l", "contact_r",
                        "slip_rate_mps", "vx", "vz", "pos_l", "pos_r"])
            w.writerows(trace)
        return row

    def crop_up(self, procs, env):
        """Park the jaw, then hang the crop (fruit_field, every anchor,
        dynamic, wet skin, per-fruit odometry) and start the abscission
        monitor. Appends their processes. None or why not ready."""
        why = self.move_to((-self.p("hang_park_radius_m"), 0.0, 0.0), 0.3)
        if why:
            return "park: " + why
        share_cfg = os.path.dirname(self.anchors_path)
        self.field_ready, self.field_specs = False, {}
        with self._lock:
            self.fruit_w.clear()
            self.knuckle.clear()
            self.detached.clear()
        wd = self.world_dir
        procs.append(subprocess.Popen(
            ["ros2", "run", "ua_ibvs_sim", "fruit_field", "--ros-args",
             "-p", "use_sim_time:=true", "-p", "world:=" + W.WORLD,
             "-p", "anchors:=" + self.anchors_path,
             "-p", "plant_model:=" + self.p("hang_plant_model"),
             "-p", "arm_model:=" + W.JAW, "-p", "jaw_link:=jaw_center_link",
             "-p", "num_fruit:=%d" % len(self.anchors), "-p", "reach_bias:=0.0",
             "-p", "clutter_physics:=dynamic",
             "-p", "fruit_odom_hz:=%.3f" % self.p("hang_fruit_odom_hz"),
             "-p", "wet_skin:=true"]
            + (["-p", "pad_material:=" + self.pad_material] if self.pad_material else [])
            + (["-p", "pedicel_twist:=true"] if self.p("hang_pedicel_twist") else []),
            stdout=open(os.path.join(wd, "fruit_field.log"), "w"), stderr=subprocess.STDOUT,
            start_new_session=True, env=env))
        procs.append(subprocess.Popen(
            ["ros2", "run", "ua_ibvs_sim", "abscission_node_enhanced", "--ros-args",
             "-p", "use_sim_time:=true", "-p", "world:=" + W.WORLD,
             "-p", "anchors:=" + self.anchors_path,
             "-p", "physics_config:=" + os.path.join(share_cfg, "fruit_physics.yaml")],
            stdout=open(os.path.join(wd, "abscission.log"), "w"), stderr=subprocess.STDOUT,
            start_new_session=True, env=env))
        t0 = time.time()
        while time.time() - t0 < self.p("hang_crop_wall_s"):
            if any(pr.poll() is not None for pr in procs):
                return "a rig process exited: %s" % [pr.args[:4] for pr in procs
                                                    if pr.poll() is not None]
            with self._lock:
                have = [n for n in self.truss if n in self.fruit_w
                        and self.now() - self.fruit_w[n][0] < 1.0]
            if self.field_ready and len(have) == len(self.truss) and self.field_specs:
                return None
            time.sleep(1.0)
        return "crop not ready after %.0f s wall (fruit_field ready %s, %d/%d truss streams)" % (
            self.p("hang_crop_wall_s"), self.field_ready, len(have), len(self.truss))


def arc_point(q0, pc, th0, phi):
    """Carriage target on the arc about pivot pc in the plane across the tool
    axis (carriage y-z), swung by phi from the start q0 (angle th0, measured
    from +y towards +z), and the unit tangent there (direction of +phi)."""
    L = math.hypot(q0[1] - pc[1], q0[2] - pc[2])
    th = th0 + phi
    tgt = np.array([q0[0], pc[1] + L * math.cos(th), pc[2] + L * math.sin(th)])
    return tgt, np.array([0.0, -math.sin(th), math.cos(th)])


def arc_squeeze_cap(ceiling_n, close_force_n, moment_nm, lever_m):
    """Squeeze allowed while the trailing pad also pushes M / L: the pad's
    load (squeeze + push) stays at the plan's ceiling. None when the push
    alone leaves less than the close force (the detach would bruise)."""
    cap = ceiling_n - moment_nm / lever_m
    return None if cap < close_force_n else cap


def trailing_pad(jaw, roll_rad, tangent):
    """Index of the finger whose pad is BEHIND the fruit for motion along
    `tangent` (carriage frame), i.e. the one that pushes it: finger axis
    (0, a_y, 0) of the pitched jaw points along (0, a_y cos r, a_y sin r)
    (as Bench.lower_finger)."""
    d = [f["axis"][1] * (math.cos(roll_rad) * tangent[1] + math.sin(roll_rad) * tangent[2])
         for f in jaw["fingers"]]
    return int(np.argmin(d))


def gz_link_positions(names):
    """World positions of named links from one /world/<W>/pose/info sample."""
    try:
        out = subprocess.run(["ign", "topic", "-e", "-n", "1", "-t",
                              "/world/%s/pose/info" % W.WORLD],
                             capture_output=True, text=True, timeout=15).stdout
    except (subprocess.TimeoutExpired, OSError):
        return {}
    res = {}
    for n in names:
        m = re.search(r'name: "%s"\s*id: \d+\s*position \{\s*x: ([-\d.e]+)\s*y: ([-\d.e]+)'
                      r'\s*z: ([-\d.e]+)' % re.escape(n), out)
        if m:
            res[n] = np.array([float(v) for v in m.groups()])
    return res


def _start_hang_world(bench):
    wd = bench.world_dir = _world_dir(bench, "hang")
    world_path = os.path.join(wd, "hang_world.sdf")
    with open(world_path, "w") as fh:
        fh.write(W.hanging_world_sdf(open(bench.scene_path).read(), bench.jaw,
                                     tuple(bench.origin) + (0.0,), roll_joint=True,
                                     carriage_y=True, carriage_yaw=True,
                                     carriage_limit_m=bench.p("hang_carriage_limit_m")))
    # the all-model TF stream of the bench is not bridged here (hundreds of links)
    args = [a for a in W.bridge_args(True, carriage_y=True, carriage_yaw=True)
            if not a.startswith("/world/%s/dynamic_pose/info@" % W.WORLD)]
    entries = [
        # fruit_field and the abscission monitor find anchors on these
        # (config/gz_bridge.yaml, the scene's own bridge)
        ("/sim/link_poses", "/world/%s/dynamic_pose/info" % W.WORLD,
         "tf2_msgs/msg/TFMessage", "ignition.msgs.Pose_V"),
        ("/sim/link_poses_all", "/world/%s/pose/info" % W.WORLD,
         "tf2_msgs/msg/TFMessage", "ignition.msgs.Pose_V"),
        ("/plant/joint_states", "/world/%s/model/%s/joint_state"
         % (W.WORLD, bench.p("hang_plant_model")), "sensor_msgs/msg/JointState",
         "ignition.msgs.Model")] + [
        ("/fruit/%s/odom" % n, "/fruit/%s/odom" % n, "nav_msgs/msg/Odometry",
         "ignition.msgs.Odometry") for n in bench.truss]
    cfg = os.path.join(wd, "hang_bridge.yaml")
    with open(cfg, "w") as fh:
        yaml.safe_dump([dict(ros_topic_name=r, gz_topic_name=g, ros_type_name=rt,
                             gz_type_name=gt, direction="GZ_TO_ROS")
                        for r, g, rt, gt in entries], fh)
    env = dict(os.environ, ROS_LOG_DIR=os.path.join(wd, "ros_log"))
    bench.world_env = env
    gz = ["ign", "gazebo", "-s", "-r", "-v", str(bench.p("gz_verbosity")), world_path]
    return [subprocess.Popen(gz, stdout=open(os.path.join(wd, "gz_hang.log"), "w"),
                             stderr=subprocess.STDOUT, start_new_session=True, env=env),
            subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + args,
                             stdout=open(os.path.join(wd, "bridge_hang.log"), "w"),
                             stderr=subprocess.STDOUT, start_new_session=True, env=env),
            subprocess.Popen(["ros2", "run", "ros_gz_bridge", "bridge_node", "--ros-args",
                              "-p", "config_file:=" + cfg],
                             stdout=open(os.path.join(wd, "hang_bridge.log"), "w"),
                             stderr=subprocess.STDOUT, start_new_session=True, env=env)]


def _start_world(bench, lighting):
    if bench.mode == "hanging":
        return _start_hang_world(bench)
    tag = lighting or "nocam"
    wd = bench.world_dir = _world_dir(bench, tag)
    world_path = os.path.join(wd, "fruit_bench_%s.sdf" % tag)
    cam = lighting is not None and bench.p("grasp_policy") != "legacy"
    with open(world_path, "w") as fh:
        fh.write(W.world_sdf(bench.jaw, 0.1, bench.mu_floor, bench.mu_floor,
                             camera=bench.gemini if cam else None,
                             lighting=bench.lights[lighting] if cam else None,
                             leaf_rgb=bench.table["leaf"]["rgb"] if cam else None,
                             cam_x=bench.pcfg["camera_standoff_m"],
                             roll_joint=bench.support,
                             ref_patch=bench.pcfg["ref_patch"]
                             if cam and bench.p("ref_patch") else None,
                             white_light=bench.pcfg["white_light"]
                             if cam and bench.p("white_light") else None,
                             dynamic_pose_hz=W.POSE_HZ if bench.pool_combined else None)
                 .replace("</world>", (bench.pool.sdf(bench.mu_floor) if bench.pooled else "")
                          + "</world>"))
    args = W.bridge_args(bench.support) + (W.camera_bridge_args() if cam else [])
    env = dict(os.environ, ROS_LOG_DIR=os.path.join(wd, "ros_log"))
    gz = ["ign", "gazebo", "-s", "-r", world_path]
    if bench.p("world_logs_per_attempt"):
        gz[3:3] = ["-v", str(bench.p("gz_verbosity"))]
    procs = [subprocess.Popen(gz, stdout=open(os.path.join(wd, "gz_%s.log" % tag), "w"),
                              stderr=subprocess.STDOUT, start_new_session=True, env=env),
             subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + args,
                              stdout=open(os.path.join(wd, "bridge_%s.log" % tag), "w"),
                              stderr=subprocess.STDOUT, start_new_session=True, env=env)]
    if bench.pooled:
        cfg = os.path.join(wd, "pool_bridge_%s.yaml" % tag)
        with open(cfg, "w") as fh:
            fh.write(bench.pool.bridge_yaml())
        procs.append(subprocess.Popen(
            ["ros2", "run", "ros_gz_bridge", "bridge_node", "--ros-args", "-p",
             "config_file:=" + cfg, "-p",
             "subscription_heartbeat:=%d" % bench.p("pool_bridge_heartbeat_ms")],
            stdout=open(os.path.join(wd, "pool_bridge_%s.log" % tag), "w"),
            stderr=subprocess.STDOUT, start_new_session=True, env=env))
    return procs


class _StartLock:
    """One world start at a time across shards (fcntl lock on a shared
    file), and at least gap_s wall between consecutive starts (the last
    start's wall time is kept in the file). Measures the wait."""

    def __init__(self, bench):
        self.on = bench.p("world_start_lock")
        self.path, self.gap = bench.p("world_start_lock_path"), bench.p("world_start_gap_s")
        self.waited = 0.0

    def __enter__(self):
        if not self.on:
            return self
        t0 = time.time()
        self.fh = open(self.path, "a+")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        self.fh.seek(0)
        try:
            last = float(self.fh.read().strip() or 0.0)
        except ValueError:
            last = 0.0
        if time.time() - last < self.gap:
            time.sleep(self.gap - (time.time() - last))
        self.waited = time.time() - t0
        return self

    def __exit__(self, *exc):
        if self.on:
            self.fh.seek(0)
            self.fh.truncate()
            self.fh.write("%.3f" % time.time())
            self.fh.flush()
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()
        return False


def _shm_clean(bench):
    """`fastdds shm clean`: removes only FastDDS shared-memory files no live
    process holds (zombies of crashed runs). (removed count, wall s)."""
    if not bench.p("shm_clean"):
        return "", 0.0
    t0 = time.time()
    before = set(os.listdir("/dev/shm"))
    import shutil
    tool = shutil.which("fastdds")
    try:
        # MEASURED: the launcher is a shell script without a shebang, so a
        # direct exec fails with "Exec format error"; run it through sh
        r = subprocess.run(["sh", tool, "shm", "clean"], capture_output=True, text=True,
                           timeout=30)
    except (OSError, TypeError, subprocess.TimeoutExpired) as e:
        return "fastdds shm clean failed: %s" % e, time.time() - t0
    if r.returncode:
        return "fastdds shm clean rc %d: %s" % (r.returncode, r.stderr.strip()[-200:]), \
            time.time() - t0
    return len(before - set(os.listdir("/dev/shm"))), time.time() - t0


WORLD_START_FIELDS = ["world_seq", "lighting", "attempt", "t_wall", "lock_wait_s", "shm_removed",
                      "stage_failed", "why", "clock_wall_s", "joint_state_wall_s",
                      "models_wall_s", "selftest_wall_s", "crop_wall_s", "ready_sim_s", "dir"]


def _log_world_start(bench, rec):
    path = os.path.join(bench.out, "world_starts.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, WORLD_START_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: rec.get(k, "") for k in WORLD_START_FIELDS})


def _await_ready(bench, procs, s_launch=0.0):
    """Staged readiness of a just-launched world. (failed stage or None,
    why, per-stage wall seconds). s_launch: the node's sim time when the
    world was launched -- the LAST world's time, still held by the node, so
    the new world's clock is the first value different from it."""
    st, t = {}, time.time()

    def dead():
        return next((("gz server" if i == 0 else "bridge %d" % i, pr.returncode)
                     for i, pr in enumerate(procs) if pr.poll() is not None), None)
    for stage, budget, ok in (
            ("clock", bench.p("stage_clock_wall_s"),
             lambda: bench.now() > 0.0 and bench.now() != s_launch),
            ("joint_state", bench.p("stage_joint_state_wall_s"), lambda: bool(bench.js))):
        t0 = time.time()
        while rclpy.ok() and not ok():
            d = dead()
            if d:
                return stage, "%s exited (code %s) before %s" % (d[0], d[1], stage), st
            if time.time() - t0 > budget:
                return stage, "no %s after %.0f s wall" % (stage, budget), st
            time.sleep(0.1)
        st[stage] = round(time.time() - t0, 2)
    # sim time must ADVANCE, not just be non-zero
    t0, s0 = time.time(), bench.now()
    while rclpy.ok() and bench.now() <= s0 + 0.1:
        if time.time() - t0 > bench.p("stage_clock_wall_s"):
            return "clock", "sim clock stuck at %.3f s for %.0f s wall" % (
                s0, bench.p("stage_clock_wall_s")), st
        time.sleep(0.05)
    t0 = time.time()
    why = bench.pool_map() if bench.pool_combined else None
    st["models"] = round(time.time() - t0, 2)
    if why:
        return "models", why, st
    t0 = time.time()
    why = bench.jaw_selftest()
    st["selftest"] = round(time.time() - t0, 2)
    if why:
        return "selftest", why, st
    if bench.mode == "hanging":
        t0 = time.time()
        why = bench.crop_up(procs, bench.world_env)
        st["crop"] = round(time.time() - t0, 2)
        if why:
            return "crop", why, st
    return None, "", st


def _stop(procs):
    for sig, wait in ((signal.SIGINT, 2.0), (signal.SIGKILL, 0.5)):
        for pr in procs:
            try:
                os.killpg(pr.pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(wait)


def _bring_up(bench, lighting):
    """Start a world for `lighting` and wait until it is READY (3 attempts).
    Staged (world_start_staged): clock ticking -> joint states -> models
    loaded (pooled fruit found) -> jaw/roll self-test; the stage that failed
    is logged per attempt in world_starts.csv. Returns its processes."""
    for attempt in range(3):
        rec = dict(lighting=lighting or "nocam", attempt=attempt + 1,
                   t_wall=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with _StartLock(bench) as lk:
            rec["shm_removed"] = _shm_clean(bench)[0]
            s_launch = bench.now()
            procs = _start_world(bench, lighting)
            rec.update(lock_wait_s=round(lk.waited, 2), world_seq=getattr(bench, "world_seq", ""),
                       dir=bench.world_dir)
            bench.gz_pid, bench.world_trial, bench.need_recycle = procs[0].pid, 0, ""
            with bench._lock:
                bench.js.clear()
                bench.frames.clear()
                # a new world restarts sim time at 0: stamped histories
                # from the last one would reject every new sample
                for h in (bench.jaw_hist, bench.rel_hist, bench.fruit_pending,
                          bench.pose_log):
                    h.clear()
                bench.fruit_hist = (None, None)
                bench.pool_idx, bench.pool_msg = {}, None
            if bench.p("world_start_staged"):
                stage, why, st = _await_ready(bench, procs, s_launch)
            else:
                stage, why, st, t_wait = None, None, {}, time.time()
                while rclpy.ok() and (bench.now() <= 0.0 or not bench.js):
                    if time.time() - t_wait > 120:
                        stage, why = "clock", "no /clock or joint_state after 120 s wall"
                        break
                    time.sleep(0.2)
                if why is None:
                    why = bench.jaw_selftest()
                    stage = "selftest" if why else None
                if why is None and bench.pool_combined:
                    why = bench.pool_map()
                    stage = "models" if why else None
        rec.update(stage_failed=stage or "", why=why or "",
                   ready_sim_s=round(bench.now(), 3) if stage is None else "",
                   **{k + "_wall_s": v for k, v in st.items()})
        _log_world_start(bench, rec)
        if stage is None:
            break
        bench.get_logger().warn("bench: world %s not ready at stage %s (%s); restarting it "
                                "(attempt %d); logs in %s" % (lighting, stage, why,
                                                              attempt + 1, bench.world_dir))
        _stop(procs)
        procs = []
    else:
        raise RuntimeError("bench: world %s not ready in 3 attempts; see %s/world_starts.csv"
                           % (lighting, bench.out))
    return procs


def _spin(ex, bench):
    """ex.spin(), surviving a subscription destroyed under it. MEASURED
    (fruit_v5_pool quick_pool, trial 2, twice): pool_park destroys the
    parked fruit's 250 Hz subscription from the trial thread while the
    executor may already hold a ready message for it; rclpy Humble then
    raises InvalidHandle ("destruction was requested") out of spin_once,
    the spin thread DIES, sim time freezes in the node, and the last
    carriage velocity drove the jaw onto both -1 m limits. That message
    is moot (its subscription is gone), so it is counted and skipped."""
    while rclpy.ok() and not ex._is_shutdown:
        try:
            ex.spin_once(timeout_sec=0.1)
        except InvalidHandle:
            bench.spin_invalid += 1


def main(args=None):
    # `kill -USR1 <pid>` writes every thread's Python stack to the log
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    rclpy.init(args=args)
    bench = Bench()
    if bench.mode == "hanging":
        bench.destroy_node()
        bench = HangBench()
    ex = MultiThreadedExecutor()
    ex.add_node(bench)
    th = threading.Thread(target=_spin, args=(ex, bench), daemon=True)
    th.start()
    trials = bench.plan_trials()
    with open(os.path.join(bench.out, "meta.json"), "w") as fh:
        json.dump(dict(mode=bench.mode, seed=bench.seed_used, n_trials=len(trials),
                       levels=bench.levels, grasp_force=bench.cfg.__dict__,
                       jaw_clear_span_m=bench.span, pad_width_m=bench.pad_w,
                       effort_limit_n=bench.effort_limit, joint_friction_n=bench.joint_friction,
                       white_balance=bench.wb, size_method=bench.size_method,
                       model_path=bench.p("model_path"), assume_wet=bench.p("assume_wet"),
                       grasp_policy=bench.p("grasp_policy"), shard_index=bench.p("shard_index"),
                       shard_count=bench.p("shard_count"),
                       world_recycle_trials=bench.p("world_recycle_trials"),
                       **{k: bench.p(k) for k in (
                           "world_recycle_trials_camera", "motion_profile",
                           "perception_visual_only", "empty_scene_check", "empty_scene_max_px",
                           "support_grasp", "ref_patch", "white_light")},
                       pad_material=bench.pad_material,
                       ign_partition=os.environ.get("IGN_PARTITION", ""),
                       ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "")),
                  fh, indent=1)
    path = os.path.join(bench.out, "trials.csv")
    rows = []
    procs = []
    if bench.p("world_start_test") > 0:
        lighting = trials[0]["lighting"] if trials else None
        try:
            for k in range(bench.p("world_start_test")):
                if bench.pooled:
                    bench.pool = FruitPool([t["spec"] for t in trials[:bench.p("pool_world_trials")]
                                            if M.fits(t["spec"], bench.span)],
                                           combined=bench.pool_combined)
                try:
                    procs = _bring_up(bench, lighting)
                except RuntimeError as e:
                    bench.get_logger().error(str(e))
                _stop(procs)
                procs = []
            bench.get_logger().info("bench done: world start test, %s"
                                    % os.path.join(bench.out, "world_starts.csv"))
        finally:
            _stop(procs)
            ex.shutdown()
            bench.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        return
    try:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, bench.csv_fields)
            w.writeheader()
            if bench.pooled and bench.p("pool_cycle_trials") > 0:
                sub = [t for t in trials if M.fits(t["spec"], bench.span)][
                    :bench.p("pool_world_trials")]
                bench.pool = FruitPool([t["spec"] for t in sub], combined=bench.pool_combined)
                n = bench.p("pool_cycle_trials")
                todo = (sub * (n // len(sub) + 1))[:n]
                worlds = 0
                while todo and rclpy.ok():
                    procs = _bring_up(bench, sub[0]["lighting"])
                    worlds += 1
                    done = bench.run_trials(todo, w, fh)
                    rows += done
                    todo = todo[len(done) + (0 if done or bench.retry_pending else 1):]
                    bench.retry_pending = None
                    _stop(procs)
                    procs = []
                bench.get_logger().info("bench: pool cycle soak: %d trials in %d world(s)"
                                        % (len(rows), worlds))
                trials = []
            for lighting in dict.fromkeys(t["lighting"] for t in trials):
                sub = [t for t in trials if t["lighting"] == lighting]
                cam = lighting is not None and bench.p("grasp_policy") != "legacy"
                k = bench.p("world_recycle_trials_camera" if cam else
                            "world_recycle_trials") or len(sub)
                if bench.mode == "hanging":
                    k = bench.trials_per_world
                if bench.pooled:
                    k = bench.p("pool_world_trials")
                i = 0
                while i < len(sub) and rclpy.ok():
                    if bench.pooled:
                        bench.pool = FruitPool([t["spec"] for t in sub[i:i + k]
                                                if M.fits(t["spec"], bench.span)],
                                               combined=bench.pool_combined)
                    procs = _bring_up(bench, lighting)
                    done = bench.run_trials(sub[i:i + k], w, fh)
                    rows += done
                    # a trial held for retry in the next world is sub[i + len(done)]
                    i += len(done) if (done or bench.retry_pending) else 1
                    bench.retry_pending = None
                    _stop(procs)
                    procs = []
        bench.get_logger().info("bench done: %s" % path)
        if bench.mode == "train":
            mp, wb, sm, cv, err = fit_ripeness(rows, bench.out, bench.pcfg)
            bench.get_logger().info(
                "ripeness model %s: white_balance=%s (5-fold CV acc %s), size=%s (train mean "
                "|err| %s %%)" % (mp, wb, {k: round(v, 3) for k, v in cv.items()}, sm,
                                  {k: round(v, 2) for k, v in err.items()}))
    finally:
        _stop(procs)
        ex.shutdown()
        bench.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
