#!/usr/bin/env python3
"""Drive harvesting: observe/search -> locked servo -> verify -> pick -> place.

ActiveSearchRuntime supplies this worker's perception/search states; Policy is
its ROS-free transition logic, not another controller or command publisher.

THE HANDOFF THIS EXISTS FOR. Neither servo law can stay in closed loop all the
way to contact. The camera sits ~0.155 m behind the jaw along the tool axis, so
as the jaw arrives at the fruit the fruit is only ~0.155 m from the lens --
inside the depth floor for PBVS, and close enough that a 40 mm fruit fills a
large part of the frame for IBVS. Real eye-in-hand harvesters solve this the
same way: servo to a PRE-GRASP STANDOFF, then fly the last short leg open-loop
along the approach axis. This node is that handoff, and it is deliberately
identical for both controllers so the comparison measures the servo laws and
not two different grasp strategies.

============================================================================
SCORING CHANGED WITH THE PORT, AND IT IS NOW A HARDER TEST (ROS2_PORT.md M-30)
============================================================================
Under Gazebo Classic the target was `cherry_tomato`, which shipped with
`<gravity>0</gravity>` because -- quoting its own model.sdf -- simulating a
pedicel "properly needs either a joint to the truss [...] or a detachable-joint
plugin, which is not installed here". Nothing held the fruit and nothing had to
be pulled, so a pick was scored as "the fruit COMES WITH THE GRIPPER on the
retreat", and that model.sdf recorded the honest limitation: "pedicel
detachment forces are NOT modelled".

They are modelled now. The fruit hangs on a real DetachableJoint from a
scaffold whose truss carries real spring stiffness that DART honours, with
gravity ON, and abscission_node severs it only when the MEASURED pedicel
tension exceeds that fruit's ripeness-dependent threshold. So the retreat is no
longer a bookkeeping check -- it is the pull that detaches the fruit, and a
grasp too weak to generate the threshold force now fails for a physical reason.

Ground truth still comes from the simulator's pose stream, and it is still
honest here precisely because it is never fed back into the controllers -- they
only ever see camera data.

ROS 2 PORT NOTES
----------------
* THE SEQUENCE RUNS ON A WORKER THREAD, under a MultiThreadedExecutor. The ROS 1
  code is a straight-line blocking script (`while not converged: sleep`), and
  the port KEEPS IT THAT WAY rather than rewriting it as a callback state
  machine, because the ordering constraints between the legs are the whole
  content of this file and a state machine would scatter them. The price is
  that the sequence must not run on the executor thread: everything it blocks
  on -- joint states, the pose stream, the converged flag -- arrives on
  callbacks, so blocking the executor would deadlock against its own inputs.
  Hence `_spin_group`, a reentrant callback group, and a daemon thread.
* `/gazebo/model_states` -> ua_ibvs_sim.link_poses.LinkPoseCache. Fortress
  publishes no such topic; see that module for the three consequences.
* THE COMMAND INTERFACE IS VELOCITY, NOT POSITION. This node was written
  against `position_controllers/JointGroupPositionController` on
  `/arm_controller/command`; the benchmark loads
  `velocity_controllers/JointGroupVelocityController` on
  `/arm_velocity_controller/commands` -- PLURAL, and the ROS 1 singular name is
  silently ignored, presenting as "the arm did not move" (the development notes). Both the
  units and the topic go through command_out.CommandPublisher, which converts
  from the same clamped setpoint and refuses a contradiction with the live
  controller_manager at startup. See M-23.
* GRAVITY-ON-RELEASE IS GONE, and its parameter with it. Under Classic the
  fruit had gravity disabled to fake a pedicel, so the sequencer had to switch
  it back on at release through `/gazebo/set_link_properties` or the fruit
  would hang in mid-air when the jaws opened. Fortress has no such service and
  needs none: the fruit has had real weight since it was spawned.
* THERE IS NO GLOBAL PARAMETER SERVER. The advance distance is read from the
  SERVO NODE's parameters with an async parameter client, not
  `rospy.get_param("/ibvs_node/...")`. Reading ONE parameter that the servo law
  also reads is what guarantees the two agree, so the coupling is preserved --
  only the mechanism changed. See `_servo_param`.
* `latch=True` -> TRANSIENT_LOCAL durability.
* Every rate and duration is measured in SIM time. This world runs well below
  real time; a wall-clock port of the acceptance suite failed a healthy 500 Hz
  broadcaster at "24 Hz" (the development notes).
"""
import collections
import json
import re
import threading

import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
from geometry_msgs.msg import PointStamped, PoseStamped, WrenchStamped
from nav_msgs.msg import Path
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from potato_arm_kinematics import arm_kin as K
from ua_ibvs_msgs.srv import AttachFruit
from ua_ibvs_sim import gz_services
from ua_ibvs_sim.link_poses import LinkPoseCache
from visual_servo_control import approach_clearance as AC
from visual_servo_control import command_out
from visual_servo_control.active_search_runtime import ActiveSearchRuntime
from visual_servo_core import vs_common as V
from visual_servo_core import joint_spec  # noqa: E402
from visual_servo_control import grasp_check  # noqa: E402
from visual_servo_control import bend_pull as BP  # noqa: E402
from visual_servo_control import place_path as PP  # noqa: E402
from visual_servo_control import transit_map as TM  # noqa: E402
from visual_servo_core import cultivar  # noqa: E402
from visual_servo_control.params import SPEC  # noqa: E402

# per finger, = GRIPPER_MAX_OPEN/2, jaw fully open. DERIVED, and it must track
# the xacro: potato_arm.urdf.xacro raised GRIPPER_MAX_OPEN 0.060 -> 0.081 on
# 2026-09-08 so the jaw can open around a Sri Lankan indeterminate table
# cultivar (54.0 mm clear span could not; see D-43). Leaving this at 0.030
# would command the fingers to a position the joint can still reach, so the
# jaw would simply never open past the old span and the change would look
# applied while doing nothing.
OPEN = 0.0405
# Closed command, per finger. The pad's inner face is 3 mm inboard of the joint
# origin, so a 20 mm-radius fruit is touched at a finger position of 23 mm.
# Commanding 10 mm asks for interference the joint cannot reach, and the
# resulting steady-state error is what the controller turns into pinch force.
#
# THE FORCE THIS BUYS IS NOT WHAT IT WAS UNDER CLASSIC, AND THAT IS RECORDED
# RATHER THAN ASSUMED. gazebo_ros_control read the PID block in
# controllers.yaml; ign_ros2_control does NOT, and nothing else does either, so
# the gains are not in force and the gripper runs on the kinematic position
# path (see controllers_potato_arm.yaml's retained measurement record). The
# ROS 1 arithmetic -- pinch = P*(rest - command) = 800*0.0125 = 10 N, capped by
# the URDF's 10 N effort limit -- therefore does NOT describe this stack. The
# command is kept identical so the geometry is unchanged and the difference is
# attributable, but any grasp-force claim on Fortress must be re-measured.
CLOSED = 0.010

#: Latched-equivalent QoS. ROS 1 `latch=True`.
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class Sequencer(ActiveSearchRuntime, Node):
    # Defaults of the D-84..D-90 switches (all "as before"). Class attributes
    # so an instance built without __init__ (the unit tests' stubs) behaves
    # as the legacy sequencer; __init__ overwrites each from its parameter.
    joint_limit_zone_rad = 0.0          # D-68 off = Eq. (15)
    grip_open = OPEN                    # D-73
    advance_accept_short_m = 0.0        # D-75 off
    transit_planner = "legacy"
    place_drop_clearance_m = -1.0
    place_drop_spread = False
    _drop_offsets = ()
    advance_target = "ranked"
    advance_handoff_gate_m = 0.04
    radius_adapt = False
    search_persist = False
    open_wait_always = True
    transit_speed_frac = 0.85
    transit_hold_at_end = False
    _handoff = None
    _target_radius_m = None
    _bucket_interior = None
    _tmap = None
    _tmap_error = None


    def _get_detection_attr(self, d, attr, default=None):
        """Get attribute from detection (works for both object and dict)."""
        if hasattr(d, attr):
            return getattr(d, attr)
        elif isinstance(d, dict):
            return d.get(attr, default)
        return default

    def __init__(self):
        super().__init__("grasp_sequencer")
        # Reentrant, so the worker thread's waits do not block the callbacks it
        # is waiting on. See the port notes.
        self._grp = ReentrantCallbackGroup()

        d = self.declare_parameter
        d("method", "ibvs")                 # ibvs | pbvs | hybrid
        d("rate", 20.0)
        d("target_source", "detector")
        d("pick_diagnostics", False)
        d("grasp_verification_fix", False)
        # HOW A GRASP IS VERIFIED (readiness plan T1.1, user decision
        # 2026-10-29). sensors = finger position + pad forces only
        # (grasp_check); the ground-truth score is computed by grasp_scorer and
        # never read here. legacy = the former in-loop ground-truth check,
        # kept unchanged for ablations (it cannot pass with
        # grasp_verification_fix:=false; defects #1, #15).
        d("grasp_verify", "sensors")
        # Open the fingers after a failed verification before the next
        # candidate (defect #16: E0' carried fruit_00 into three more picks).
        d("release_on_fail", True)
        d("grip_joint", "gripper")
        d("finger_link", "left_finger_link")
        d("pad_force_topic", "/tactile_node/pad_force")
        # Sensor samples judged per verification (median), sim seconds.
        d("verify_window_s", 0.5)
        # A fine approach that ends WITHOUT converging (timeout, stop not
        # acknowledged) aborts: back out to the standoff and take the next
        # candidate (readiness plan T1.2). False = the former behaviour, where
        # it advanced onto the fruit anyway unless pick_diagnostics was on
        # (defect #2).
        d("approach_timeout_abort", True)
        # Arm command arbitration (readiness T1.4): this node names who owns the
        # arm on this topic -- itself after startup and during its own legs,
        # the servo while it is enabled. arm_cmd_arbiter forwards only the
        # owner. Harmless without an arbiter: nothing subscribes.
        d("arm_select_topic", "/arm_cmd/select")
        # Gate the sensor verdict on the finger gap too (grasp_check). False
        # = force only (user decision 2026-10-29, see grasp_check).
        d("grasp_gap_gate", False)
        # readiness T3.8: the wrist load cell's added load (median |F| after
        # the retreat minus just before the close) is logged in every sensor
        # verdict; grasp_wrist_gate:=true also requires it to reach half the
        # cultivar's fruit weight.
        d("wrist_wrench_topic", "/tactile_node/wrist_wrench")
        d("grasp_wrist_gate", False)
        d("base_reposition", False)
        d("servo_timeout_s", 45.0)
        # PHASE 6: 0.02 -> 0.04 m/s on the open-loop advance onto the fruit.
        # This is the leg that actually contacts the tomato, so it is the one
        # slip and peak force should respond to most.
        d("advance_speed_mps", 0.04)
        d("grip_settle_s", 2.0)
        d("retreat_m", 0.06)
        # ---- detachment motion (readiness T3.5, report H4) ----
        # straight = the retreat above, as before. bend_pull = retreat
        # bend_pull_retreat_m along the approach axis, then turn the fruit
        # SIDEWAYS about the estimated abscission zone by bend_pull_bend_rad and
        # hold (bend_pull.py; user decisions 2026-10-29/30; use with the sim's
        # pedicel_twist:=true). The bend defaults to M_lim / k_knuckle from the
        # anchor meta (cultivar.detach_bend_rad, 31.8 deg = the report's 32).
        d("detach_mode", "straight")
        # Defect #19 (user decision 2026-10-29): the place approach drove a
        # straight jaw line from the fruit to the bucket through the canopy and
        # stalled at the joint effort limits, knocking fruit off. Now: back out
        # along the pick's approach axis until the jaw is in front of every
        # pickable fruit (radius reach_min_m - one fruit diameter), then a
        # joint-space transit to above the bucket. true = the straight line.
        d("legacy_place_path", False)
        d("bend_pull_retreat_m", 0.065)
        d("bend_pull_bend_rad", 0.0)          # 0 = cultivar.detach_bend_rad()
        d("bend_pull_step_deg", 1.0)
        d("bend_pull_side", 1)                # +1 / -1: which way about the tool axis
        # >= 3 ticks of the slowest envelope evaluator (abscission node, 50 Hz:
        # 0.06 s; the plugin's 3 physics steps are 6 ms) and >= 2 control periods
        d("bend_pull_hold_s", 0.1)
        d("gripper_len_m", K.GRIPPER_LEN_DEFAULT)
        d("success_move_m", 0.02)
        # How close a fruit must still be to the jaw to count as CARRIED, not
        # merely displaced. 0.06 m is a little over two of the largest fruit
        # radii on this plant (23.6 mm), so a fruit genuinely in or against the
        # jaws passes and one that has fallen away does not. See the grasp test
        # below for why displacement alone is not sufficient.
        d("grasp_radius_m", 0.06)
        d("move_timeout_s", 30.0)
        d("arrive_settle_s", 1.5)
        d("arrive_tol_m", 0.010)
        # joint-space legs (transit, place descent): arrival check after the
        # last setpoint (defect found in S38). source: CHOICE -- 0.02 rad is
        # under 4 mm at the jaw's 0.19 m lever; 3 s is several times the
        # 0.8 rad/s rate cap's time to close 0.5 rad.
        d("transit_arrive_tol_rad", 0.02)
        d("transit_settle_s", 3.0)
        # D-68 / MATH_SPEC Eq. (15b): jaw-line moves fade out a joint driving
        # into its limit; 0 = the unweighted inverse.
        d("joint_limit_zone_rad", 0.25)
        # D-71: before the coarse leg, a planned joint-space transit to a
        # standoff pose (vs_common.standoff_witness) that puts the fruit on the
        # servo's goal ray with every joint outside the Eq. (15b) zone; the
        # fine IBVS then starts there. False = coarse PBVS from wherever the
        # arm is, as before. Falls back to PBVS when no such pose exists.
        d("standoff_transit", False)
        d("standoff_transit_retract_m", 0.06)
        # D-77: place transit lifts the jaw this far before turning base_z
        # toward the bucket (0 = straight joint-space line, as before)
        d("place_transit_lift_m", 0.0)
        # D-78: a stalled descent with the jaw within this of the drop point in
        # xy (and not below it) releases there (0 = fail, as before)
        d("place_release_xy_tol_m", 0.0)
        # D-110: after the jaw opens at the drop, wait (up to this many sim s
        # past the 1.0 s open settle) until the wrist load cell shows the fruit
        # gone: its added load (median |F| over place_release_confirm_window_s
        # minus the empty-jaw baseline taken before the close) below
        # place_release_confirm_frac x the cultivar's fruit weight. 0 = off, as
        # before (PP20 it9: 5/5 mod9 scored-outside fruit were still in the
        # opened jaw 1.25-3.18 s after release).
        d("place_release_confirm_max_s", 0.0)
        d("place_release_confirm_frac", 0.25)
        d("place_release_confirm_window_s", 0.3)
        # D-104: a canopy back-out that stops short of the clear radius gets a
        # second, radial leg at the same yaw and height (False = fail, as before)
        d("backout_radial_completion", False)
        # D-106: legacy-path transit goal over the bucket: legacy = bucket pose
        # + 0.10 m (jaw 0.010 m above the rim), above_rim = rim + one diameter
        d("place_rim_approach", "legacy")
        # D-106: lifts (m, total from the stop) tried before re-running a
        # refused radial completion ([] = none, as before)
        d("backout_radial_lifts_m", [0.0])
        # D-84: transit legs (standoff, carry to the bucket, return) planned on
        # the traversal map (transit_map.py: lattice roadmap, Dijkstra,
        # shortcut, stop-free retiming). legacy = the hand-built sequences
        # (D-71/D-73/D-77/#19), which also remain the fall-back when the map
        # finds no path.
        d("transit_planner", "legacy")      # legacy | map
        d("transit_map_soft_m", 0.04)       # clearance below which a pose costs more
        d("transit_map_soft_w", 3.0)        # weight of that cost
        d("transit_map_relax_m", 0.04)      # a leg may START/END this deep in the model
        d("transit_blend_s", 0.4)           # corner-blend window of the retiming
        d("transit_map_cache_dir", "/tmp/transit_map_cache")
        # a leg's unreachable end is left / entered vertically: lifts tried, m
        d("transit_lift_steps_m", [0.04, 0.08, 0.12, 0.16])
        # each fruit the detector reported is an obstacle this much larger
        # than its measured radius (its 3-D estimate moved by up to 27 mm
        # between views, MEASURED run 10; the pedicel and calyx sit above it)
        d("transit_fruit_margin_m", 0.010)
        # D-91: after a streamed trajectory (arrived or not) command the
        # measured pose once, i.e. zero velocity. The velocity controller
        # holds its last command; MEASURED pilot 1 (2026-11-10, pick 3): the
        # leg returned inside transit_arrive_tol_rad with -0.27 rad/s still
        # commanded on base_z and the arm ran 1.1 rad past the bucket during
        # the release and the next leg. false = as before.
        d("transit_hold_at_end", False)
        # D-87: the drop pose is searched on the traversal map: the lowest
        # release height (from the drop point up to this much above it) whose
        # best tool pitch clears the bucket by place_drop_clear_min_m.
        d("place_drop_raise_max_m", 0.06)
        d("place_drop_raise_step_m", 0.01)
        d("place_drop_clear_min_m", 0.005)
        # D-87: release height from the bucket's own geometry. < 0 keeps the
        # former drop point (bucket pose + 0.03 m, which is BELOW the base
        # bucket's floor top + one fruit radius: every descent ended pressed on
        # the floor and waited out transit_settle_s). >= 0: the jaw stops with
        # the carried fruit's underside this far above the floor.
        d("place_drop_clearance_m", -1.0)
        # D-96: spread successive releases over the bucket floor (Eq. 67)
        # instead of releasing every fruit over the centre, where a later fruit
        # came to rest on an earlier one above the rim plane (PP20 it2, D-94 c).
        # Needs place_drop_clearance_m >= 0 (the floor geometry).
        d("place_drop_spread", False)
        # D-108: a spread candidate counts only if its drop pose clears the
        # bucket (place_drop_clear_min_m, traversal map) within this raise
        # above the drop point. MEASURED PP20 it7+it8 (mod7, mod8, pilot8):
        # every drop raised 0.06 m (pitch 74-82 deg; the (-, +) corner) came to
        # rest 0.12-0.19 m from its aim (19 of 19), drops raised 0.01-0.02 m
        # 0.012 m (median). < 0 = off (any IK-reachable candidate, as D-96).
        d("place_spread_raise_max_m", -1.0)
        # D-88: where the open-loop advance aims. ranked = the candidate's 3-D
        # point from the ranking view (as before); handoff = the point the
        # servo measured when it converged (pixel + its own range), which is
        # the hybrid estimate: lateral from the image, range from stereo or
        # the held radius.
        d("advance_target", "ranked")       # ranked | handoff | handoff_lateral (D-93)
        d("advance_handoff_gate_m", 0.04)   # handoff point must lie this close to the goal point
        # D-85: the sequencer's own uses of the fruit radius (slow zone, clear
        # radius, carried-fruit sphere) follow the servo's held R_hat.
        d("radius_adapt", False)
        # D-89: with picks left and nothing to rank, go back to the pose the
        # scene was first observed from and look again for search_persist_s
        # before ending the harvest. MEASURED baseline seed 1 (2026-11-10): a
        # failed place left the arm over the bucket; the next search ranked
        # from there, saw no fruit, and the fourth fruit was never attempted.
        d("search_persist", False)
        d("search_persist_s", 3.0)
        # D-90: the transit trajectory's speed as a fraction of transit_vmax.
        # The command is (reference - measured) * rate, so a reference flown
        # AT the rate cap is clamped whenever it leads; K.plan's quintic only
        # touches the cap at its peak.
        d("transit_speed_frac", 0.85)
        # D-90: false skips the grip_settle_s wait before the advance when the
        # fingers already read open (they are, after every release).
        d("open_wait_always", True)
        # D-81: a detection within this xy radius of the drop point is a
        # harvested fruit (in the bucket), never a candidate
        d("harvested_zone_m", 0.15)
        # D-75: an advance that stalls within this of its target still closes
        # (0 = off). pick_place passes FINGER_LEN/2.
        d("advance_accept_short_m", 0.0)
        # D-74 (NaN = off): see standoff_witness's elbow_min / base_z_range
        d("standoff_elbow_min_rad", float("nan"))
        d("standoff_base_z_max_rad", float("nan"))
        d("standoff_camera_z_min_m", float("nan"))  # D-75
        # D-72: keep the locked target when the detector restarts the same
        # fruit's track (active_search_runtime._rebind_locked). False = off.
        d("target_rebind", False)
        d("correct_timeout_s", 12.0)
        d("correct_gain", 0.6)
        d("correct_progress_m", 0.001)
        d("correct_stall_s", 2.0)
        # base_link's pose in the world, to compare world-frame fruit poses
        # against base-frame jaw positions. MUST MATCH what the launch file
        # passed to the xacro (scene_geometry.base_z_world /
        # scene_geometry.base_xy_world) -- a disagreement here does not fail,
        # it silently displaces every world<->base conversion by the gap
        # (Part A, D-53: base_x/y_world used to be hard-coded (0,0) here
        # while the greenhouse crop needs the arm moved to reach anything).
        d("base_x_world", 0.0)
        d("base_y_world", 0.0)
        d("base_z_world", 0.38)
        d("auto_start", True)
        d("start_delay_s", 0.0)
        d("shutdown_when_done", True)
        # ------------------------------------------------------- pick & place
        d("place_enabled", False)
        # Release point for the fruit, in base_link. Reachability is a hard
        # constraint on this arm, not a preference: max jaw reach is
        # L1+L2+gripper_len = 0.392 m and the comfortable envelope is a shell
        # at radius 0.24..0.32.
        d("place_jaw_xyz", [0.1226, -0.2628, 0.020])
        d("lift_m", 0.045)
        # PHASE 6: 0.6 -> 0.8 rad/s, and 0.8 is a CEILING, not a preference.
        # This bounds the TRANSIT legs (carry and return), which arm_kin.plan()
        # turns into a quintic whose PEAK velocity is 1.875x the average. So
        # the URDF's 1.5 rad/s travel rate caps the average at
        #     1.5 / 1.875 = 0.80 rad/s
        # and anything above that would command a peak past the declared
        # hardware limit. 1.0 was the obvious round number and is NOT safe.
        #   source of the URDF ceiling: potato_arm.urdf.xacro <limit velocity>.
        #   source of the 1.875 factor: arm_kin.segment(), quintic peak/mean.
        d("plan_vmax", 0.8)
        d("plan_rate_hz", 20.0)
        d("plan_check_ticks", False)
        d("place_tol_m", 0.12)
        d("home_q", [0.0, -2.0995, 2.7322, 1.3708])
        d("grip_open_m", OPEN)
        d("grip_closed_m", CLOSED)
        d("advance_extra_m", 0.0)
        # ---------------------------------------------------- harvest campaign
        d("harvest_all", False)
        d("max_picks", 50)
        # Defect #20 (readiness, found in T2/P2_check_seed2): a cycle reported
        # SUCCESS whenever the RUN had ever verified a grasp, and counted the
        # grasp before the place, so the harvest loop logged "4 picked, 0
        # failed" for one grasp whose place failed. Now a cycle succeeds only
        # if it PLACED a fruit. true = the former counting, for comparison.
        d("legacy_harvest_count", False)
        d("reach_min_m", 0.24)
        d("reach_max_m", 0.32)
        d("reach_z_abs_m", 0.06)
        d("carry_mode", "plan")             # plan | pbvs
        d("fruit_prefix", "fruit_")
        d("world", "ibvs_bench")
        # ------------------------------------------------------ FAST PICK & PLACE (Phase 5)
        # Trajectory blending: blend between waypoints instead of stopping
        d("blend_radius_m", 0.015)          # blend radius at waypoints (m)
        # Parallel perception during transport
        d("parallel_perception", True)
        # Return to near next target instead of home
        d("return_near_next", True)
        # Fast velocity/accel for transit
        # rad/s for transit legs. Was 1.0, above the 0.8 rad/s ceiling every
        # command is now held to (command_out.rate_caps, readiness T2.1), so a
        # 1.0 plan would be streamed faster than the arm is allowed to follow.
        # Defaults to that same ceiling (params.SPEC max_joint_rate).
        d("transit_vmax", float(SPEC["max_joint_rate"][1]))
        d("transit_accel", 2.0)             # rad/s^2 for transit
        # Enable fast pick-and-place state machine
        d("fast_mode", True)
        # ------------------------------------------------------ PICK-AND-PLACE FSM (Phase 8)
        # Blob search timeout per view (seconds)
        d("blob_search_timeout_s", 1.2)
        # Angular sweep step for blob search (degrees)
        d("search_step_deg", 15.0)
        # Max sweep steps before giving up
        d("max_search_sweeps", 12)
        # Topic to query bucket pose (PoseStamped)
        d("bucket_frame_topic", "/bucket_tf_pose")
        # PBVS-to-IBVS switch radius (m)
        d("picking_switch_radius_m", 0.10)
        # Safe intermediate joint pose (5 comma-separated rad); empty = derived
        d("intermediate_pose_q", "")
        # Emit structured summary log at end of run
        d("fsm_log_summary", True)
        # Verify distance threshold (m) for grasp confirmation
        d("verify_distance_m", 0.05)
        # CONTACT-ABORT GUARD on the final advance. A finger that meets fruit
        # it was not aimed at does not stop the leg: the endpoint correction
        # keeps pushing until its stall timer expires, by which time the jaw is
        # wedged in the truss (MEASURED: 16.1 N on one finger, the fruit shoved
        # 0.027 m, against 0.14 N peak in free motion). With the guard the
        # advance stops at the first sustained load above the threshold, backs
        # out along the line it came in on, and the candidate is skipped.
        d("contact_abort_enabled", True)
        # |F| on either finger load cell, N.
        d("contact_abort_threshold", 2.5)
        # Consecutive over-threshold samples required. 1 = trip on the first
        # sample: requiring 2 let the load reach 12.45 N against 2.5 N (Fix 2).
        d("contact_abort_samples", 1)
        # The last part of the advance runs at approach_slow_speed (m/s): from
        # approach_slow_zone (m) BEFORE the expected fruit surface, i.e. while
        # the jaw is within fruit_radius_m + approach_slow_zone of the target,
        # with fruit_radius_m read off the running detector. Overshoot past
        # the threshold scales with v: the Phase 2 dense run tripped at 12.45 N
        # (9.95 N over 2.5 N) and peaked at 16.19 N at 0.04 m/s, i.e. 249 N per
        # m/s at trip and 342 N per m/s to the peak. At 0.003 m/s that is
        # 0.75 N over at trip (< 1 N) and a 3.53 N peak (< 4 N).
        d("approach_slow_zone", 0.015)
        # CONTACT ABORTS (user decision 2026-10-28, part B). MEASURED: plantfix
        # pp_a1 pick 2, the left finger struck a neighbour fruit (fruit_01) in
        # the 0.04 m/s part of the advance; the first load sample was already
        # 15.36 N and the guard tripped on it (latency <= one 5 ms sample):
        # the force comes from the speed, not the guard. The target was a
        # 6.7 mm sliver of a mostly hidden fruit, so the slow zone, placed from
        # its centre, began behind the real surface; pp_after3 pick 2 (22.58 N)
        # went for one half of a fruit seen as two blobs.
        # slow_whole_advance: the whole final advance at approach_slow_speed
        # (False = only the last fruit_radius_m + approach_slow_zone).
        d("slow_whole_advance", True)
        # min_target_radius_fraction: a target whose measured radius is below
        # this fraction of the detector's fruit_radius_m is a SLIVER (user
        # decision 2026-10-28): it first gets a viewpoint move -- the coarse
        # leg, which brings the camera to the standoff -- to see more of the
        # fruit, and is skipped (and logged) only if it is still a sliver
        # there (0 = no sliver rule).
        d("min_target_radius_fraction", 0.5)
        d("approach_slow_speed", 0.003)
        d("detector_node", "/tomato_detector")
        # How far to back out along the approach axis, m. 0 = all the way to
        # the standoff pose the advance started from.
        d("contact_retreat_distance", 0.0)
        # A load reading older than this (sim s) is not trusted to mean "no
        # contact"; the guard says so instead of silently passing.
        d("contact_load_timeout_s", 1.0)
        # A later ranking drops any candidate this close (m) to a target that
        # was skipped on contact, so a re-detected blob is not tried again.
        d("contact_skip_radius_m", 0.015)
        # A servo leg whose locked target goes unseen (no new perception frame
        # containing it, e.g. the track was retired) for this many SIM seconds
        # stops, backs out to the standoff, marks the fruit lost_target and
        # moves on. Without it the leg waits out servo_timeout_s (90 s from
        # pick_place.launch.py) holding pose on an empty detection array.
        d("target_loss_timeout", 3.0)
        d("lost_target_skip_radius_m", 0.015)
        # VIEW ACQUISITION (user decision 2026-10-28). The coarse PBVS leg only
        # moves on live detections of the locked target, so a target out of
        # view at its start never comes into view and the leg times out
        # (plantfix pp_*: picks 3 and 4, fruit 10-15 cm above the rest). With
        # it, a target not in the current frame first gets the camera moved
        # back to the joint pose its scan saw it from; the tracker gives it its
        # old ID by 3D gating, and only then does the coarse leg start. The loss
        # window then runs from ARRIVAL (view_reacquire_timeout_s), not during
        # the move. False restores the old start.
        d("view_acquisition", True)
        # T3.6 TARGET RETENTION (readiness plan): on a target loss in the coarse
        # or fine leg, back out to the standoff and try ONE viewpoint change
        # (_acquire_view: the scan viewpoint, re-acquisition by ID or 3D
        # position) before abandoning; the approach restarts once. The servo's
        # side of it (holding the target on its prediction) is the servo's own
        # target_retention parameter. False = abandon on the first loss.
        d("target_retention", False)
        d("view_reacquire_timeout_s", 3.0)
        # The servo legs may leave a joint slightly past the planner's bounds
        # (plantfix pp_a2: base_x -135.6 deg against -135.0, and the view move
        # was refused at its own start). Plan from the pose clamped into the
        # bounds when it is at most this far out; further is refused.
        d("view_start_clamp_deg", 3.0)
        # Re-acquire by 3D position as well as by ID: a fruit out of view long
        # enough is retired and may come back under a new track ID (pp_a3:
        # tracks 3 and 4 returned as 21 and 22). At the scan viewpoint, the
        # detection nearest the target's stored base-frame point within this
        # gate (~ one fruit radius; neighbouring centres sit ~2 radii apart)
        # becomes the locked target.
        d("view_reacquire_gate_m", 0.03)
        # ARM-BODY CLEARANCE (user decision 2026-10-28, item 5). The contact
        # guard reads the finger load cells only. MEASURED plantfix pp_a4 pick
        # 4 (scripts/plantfix/arm_clearance.py): the WRIST, 12 mm from a
        # neighbouring fruit at the end of the coarse leg, ran into it in the
        # fine leg (-4.1 mm) and broke its pedicel. With this,
        # the view-acquisition move (before it starts) and every tick of the
        # coarse and fine legs measure every moving collision body against the
        # neighbouring fruit the detector has reported this pick and the
        # scene's trusses (approach_clearance.py); under the margin the leg
        # stops, backs out to the standoff and the target is skipped
        # (skipped_clearance). False (for now the default: pp_a5 stopped every
        # pick on phantom detections at the wrist) restores the old legs.
        d("approach_body_clearance", False)
        # MEASURED pp_a4 (arm_clearance.py --stages, true fruit): in the view,
        # coarse and fine legs the fingers kept >= 15.7 mm and the rest of the
        # arm >= 33 mm from non-target fruit, except the knock-on. The final
        # advance is NOT checked: there the wrist passes a neighbour at 7 mm
        # without touching it (pick 1).
        d("approach_clearance_margin_m", 0.005)
        # The trusses: search_scene_sdf's cylinders whose name matches
        # (single_plant: the 8 peduncle collisions, p00_tNN_ped, and the 16
        # rachis segments that carry the fruit, p00_tNN_rNN, visual only).
        d("approach_clearance_truss_pattern", r"_t\d+_(ped_collision|r\d+_visual)")
        d("weld_timeout_s", 15.0)
        d("plate_move_timeout_s", 30.0)
        d("contact_load_topics", ["/gripper/left/load", "/gripper/right/load"])
        # ------------------------------------------------------ command wiring
        d("command_topic", "/arm_velocity_controller/commands")
        d("command_interface", command_out.VELOCITY)
        d("gripper_topic", "/gripper_controller/commands")

        def p(n):
            return self.get_parameter(n).value

        self.method = p("method")
        self.rate_hz = float(p("rate"))
        self.target_source = p("target_source")
        self.pick_diagnostics = bool(p("pick_diagnostics"))
        self.grasp_verification_fix = bool(p("grasp_verification_fix"))
        self.grasp_verify = str(p("grasp_verify"))
        if self.grasp_verify not in ("sensors", "legacy"):
            raise ValueError("grasp_verify must be 'sensors' or 'legacy', not %r"
                             % self.grasp_verify)
        self.release_on_fail = bool(p("release_on_fail"))
        self.grip_joint = str(p("grip_joint"))
        self.finger_link = str(p("finger_link"))
        self.verify_window_s = float(p("verify_window_s"))
        self.grasp_gap_gate = bool(p("grasp_gap_gate"))
        self.grasp_wrist_gate = bool(p("grasp_wrist_gate"))
        self.wrist_min_N = 0.5 * cultivar.fruit_mass_kg() * 9.81
        self._wrist_samples = collections.deque(maxlen=4000)
        self._wrist_before = []
        self._last_wrist_delta = None
        self.approach_timeout_abort = bool(p("approach_timeout_abort"))
        # (t_sim, value) samples for the sensor verdict
        self._grip_samples = collections.deque(maxlen=2000)
        self._pad_samples = collections.deque(maxlen=2000)
        self._last_servo_state = None
        self._last_servo_error = None
        self.base_reposition = bool(p("base_reposition"))
        self.servo_timeout = float(p("servo_timeout_s"))
        self.advance_speed = float(p("advance_speed_mps"))
        self.grip_settle_s = float(p("grip_settle_s"))
        self.retreat_m = float(p("retreat_m"))
        self.detach_mode = str(p("detach_mode"))
        self.legacy_place_path = bool(p("legacy_place_path"))
        self._last_approach = None
        if self.detach_mode not in ("straight", "bend_pull"):
            raise ValueError("detach_mode must be straight or bend_pull, not %r" % self.detach_mode)
        self.bend_pull_retreat_m = float(p("bend_pull_retreat_m"))
        self.bend_pull_bend_rad = float(p("bend_pull_bend_rad")) or cultivar.detach_bend_rad()
        self.bend_pull_step_rad = float(np.radians(p("bend_pull_step_deg")))
        self.bend_pull_side = 1 if int(p("bend_pull_side")) >= 0 else -1
        self.bend_pull_hold_s = float(p("bend_pull_hold_s"))
        self.gripper_len = float(p("gripper_len_m"))
        self.success_move_m = float(p("success_move_m"))
        self.grasp_radius_m = float(p("grasp_radius_m"))
        self.move_timeout_s = float(p("move_timeout_s"))
        self.arrive_settle_s = float(p("arrive_settle_s"))
        self.arrive_tol_m = float(p("arrive_tol_m"))
        self.transit_arrive_tol_rad = float(p("transit_arrive_tol_rad"))
        self.transit_settle_s = float(p("transit_settle_s"))
        self.joint_limit_zone_rad = float(p("joint_limit_zone_rad"))
        self.standoff_transit = bool(p("standoff_transit"))
        self.standoff_transit_retract_m = float(p("standoff_transit_retract_m"))
        self.place_transit_lift_m = float(p("place_transit_lift_m"))
        self.place_release_xy_tol_m = float(p("place_release_xy_tol_m"))
        self.place_release_confirm_max_s = float(p("place_release_confirm_max_s"))
        self.place_release_confirm_frac = float(p("place_release_confirm_frac"))
        self.place_release_confirm_window_s = float(p("place_release_confirm_window_s"))
        self.backout_radial_completion = bool(p("backout_radial_completion"))
        self.place_rim_approach = str(p("place_rim_approach"))
        self.backout_radial_lifts_m = [float(v) for v in p("backout_radial_lifts_m") if float(v) > 0.0]
        if self.place_rim_approach not in ("legacy", "above_rim"):
            raise ValueError("place_rim_approach must be legacy or above_rim, not %r"
                             % self.place_rim_approach)
        self.transit_planner = str(p("transit_planner"))
        if self.transit_planner not in ("legacy", "map"):
            raise ValueError("transit_planner must be legacy or map, got %r" % self.transit_planner)
        self.transit_map_soft_m = float(p("transit_map_soft_m"))
        self.transit_map_soft_w = float(p("transit_map_soft_w"))
        self.transit_map_relax_m = float(p("transit_map_relax_m"))
        self.transit_blend_s = float(p("transit_blend_s"))
        self.transit_map_cache_dir = str(p("transit_map_cache_dir"))
        self.transit_lift_steps_m = [float(v) for v in p("transit_lift_steps_m")]
        self.transit_fruit_margin_m = float(p("transit_fruit_margin_m"))
        self.transit_hold_at_end = bool(p("transit_hold_at_end"))
        self.place_drop_raise_max_m = float(p("place_drop_raise_max_m"))
        self.place_drop_raise_step_m = float(p("place_drop_raise_step_m"))
        self.place_drop_clear_min_m = float(p("place_drop_clear_min_m"))
        self.place_drop_clearance_m = float(p("place_drop_clearance_m"))
        self.place_drop_spread = bool(p("place_drop_spread"))
        self.place_spread_raise_max_m = float(p("place_spread_raise_max_m"))
        self._drop_offsets = []         # D-96: bucket-frame offsets released over so far
        self.advance_target = str(p("advance_target"))
        if self.advance_target not in ("ranked", "handoff", "handoff_lateral"):
            raise ValueError("advance_target must be ranked, handoff or handoff_lateral, got %r"
                             % self.advance_target)
        self.advance_handoff_gate_m = float(p("advance_handoff_gate_m"))
        self.radius_adapt = bool(p("radius_adapt"))
        self.search_persist = bool(p("search_persist"))
        self.search_persist_s = float(p("search_persist_s"))
        self.transit_speed_frac = float(p("transit_speed_frac"))
        self.open_wait_always = bool(p("open_wait_always"))
        self._tmap = None               # the traversal map, built on first use
        self._tmap_error = None
        self._handoff = None            # the servo's last hand-off record (dict)
        self._target_radius_m = None    # this pick's held R_hat (radius_adapt)
        self._fruit_seen = AC.FruitMap(0.03)   # fruit the detector reported (map obstacles)
        self._bucket_interior = None
        self._transit_log = []          # one record per planned leg
        self.harvested_zone_m = float(p("harvested_zone_m"))
        self.advance_accept_short_m = float(p("advance_accept_short_m"))
        _em = float(p("standoff_elbow_min_rad"))
        _bz = float(p("standoff_base_z_max_rad"))
        self.standoff_elbow_min = None if np.isnan(_em) else _em
        self.standoff_base_z_range = None if np.isnan(_bz) else (float(V.LIMITS[0, 0]), _bz)
        _cz = float(p("standoff_camera_z_min_m"))
        self.standoff_camera_z_min = None if np.isnan(_cz) else _cz
        self.target_rebind = bool(p("target_rebind"))
        self.correct_timeout_s = float(p("correct_timeout_s"))
        self.correct_gain = float(p("correct_gain"))
        self.correct_progress_m = float(p("correct_progress_m"))
        self.correct_stall_s = float(p("correct_stall_s"))
        self.base_z_world = float(p("base_z_world"))
        # ONE array, used everywhere a world<->base_link conversion happens
        # below -- previously each site re-wrote np.array([0.0, 0.0,
        # self.base_z_world]) by hand, which is exactly how base_x/y_world
        # could be added to the parameters above and still leave every
        # conversion silently assuming the base sits at world (0, 0).
        self.base_off = np.array(
            [float(p("base_x_world")), float(p("base_y_world")), self.base_z_world])
        self.start_delay_s = float(p("start_delay_s"))
        self.shutdown_when_done = bool(p("shutdown_when_done"))
        self.place_enabled = bool(p("place_enabled"))
        self.place_xyz = np.asarray(p("place_jaw_xyz"), dtype=float)
        self.lift_m = float(p("lift_m"))
        self.plan_vmax = float(p("plan_vmax"))
        self.plan_rate_hz = float(p("plan_rate_hz"))
        self.plan_check_ticks = bool(p("plan_check_ticks"))
        self.place_tol_m = float(p("place_tol_m"))
        self.home_q = list(p("home_q"))
        self.grip_open = float(p("grip_open_m"))
        self.grip_closed = float(p("grip_closed_m"))
        self.harvest_all = bool(p("harvest_all"))
        self.max_picks = int(p("max_picks"))
        self.legacy_harvest_count = bool(p("legacy_harvest_count"))
        self.reach_min = float(p("reach_min_m"))
        self.reach_max = float(p("reach_max_m"))
        self.reach_z_abs = float(p("reach_z_abs_m"))
        self.carry_mode = p("carry_mode")
        self.fruit_prefix = p("fruit_prefix")
        self.world = p("world")
        # FAST PICK & PLACE (Phase 5)
        self.blend_radius = float(p("blend_radius_m"))
        self.parallel_perception = bool(p("parallel_perception"))
        self.return_near_next = bool(p("return_near_next"))
        self.transit_vmax = float(p("transit_vmax"))
        self.transit_accel = float(p("transit_accel"))
        self.fast_mode = bool(p("fast_mode"))
        if self.detach_mode == "bend_pull" and not self.fast_mode:
            # only the FSM cycle has the bend; the legacy cycle would ignore it
            raise ValueError("detach_mode:=bend_pull needs fast_mode:=true")
        # PICK-AND-PLACE FSM (Phase 8)
        self.blob_search_timeout_s = float(p("blob_search_timeout_s"))
        self.search_step_deg = float(p("search_step_deg"))
        self.max_search_sweeps = int(p("max_search_sweeps"))
        self.bucket_frame_topic = p("bucket_frame_topic")
        self.picking_switch_radius_m = float(p("picking_switch_radius_m"))
        _intermediate_q = str(p("intermediate_pose_q")).strip()
        if _intermediate_q:
            self.intermediate_q = [float(v) for v in _intermediate_q.replace(";", ",").split(",")]
            if len(self.intermediate_q) != 5:
                raise RuntimeError("intermediate_pose_q must have 5 values")
        else:
            self.intermediate_q = None
        self.fsm_log_summary = bool(p("fsm_log_summary"))
        # Verify distance threshold (m)
        self.verify_distance_m = float(p("verify_distance_m"))
        self.contact_abort_enabled = bool(p("contact_abort_enabled"))
        self.contact_abort_threshold = float(p("contact_abort_threshold"))
        self.contact_abort_samples = max(1, int(p("contact_abort_samples")))
        self.approach_slow_zone = float(p("approach_slow_zone"))
        self.slow_whole_advance = bool(p("slow_whole_advance"))
        self.min_target_radius_fraction = float(p("min_target_radius_fraction"))
        self.approach_slow_speed = float(p("approach_slow_speed"))
        self.detector_node = str(p("detector_node"))
        self._fruit_radius_m = None
        self._trip_peak = None   # running max |F| from a contact trip until disarmed
        self._guard_armed = False  # True only inside a guarded _move_jaw_to
        self._guard_trip = None    # (N, topic, sim s) set by the load callback
        self.contact_retreat_distance = float(p("contact_retreat_distance"))
        self.contact_load_timeout_s = float(p("contact_load_timeout_s"))
        self.contact_skip_radius_m = float(p("contact_skip_radius_m"))
        self.target_loss_timeout = float(p("target_loss_timeout"))
        self.target_retention = bool(p("target_retention"))
        self._retention = []            # T3.6: one record per retry
        self.view_acquisition = bool(p("view_acquisition"))
        self.view_reacquire_timeout_s = float(p("view_reacquire_timeout_s"))
        self.view_start_clamp_rad = np.radians(float(p("view_start_clamp_deg")))
        self.view_reacquire_gate_m = float(p("view_reacquire_gate_m"))
        self.approach_body_clearance = bool(p("approach_body_clearance"))
        self.approach_clearance_margin_m = float(p("approach_clearance_margin_m"))
        self.approach_clearance_truss_pattern = str(p("approach_clearance_truss_pattern"))
        self.lost_target_skip_radius_m = float(p("lost_target_skip_radius_m"))
        self.weld_timeout_s = float(p("weld_timeout_s"))
        self.plate_move_timeout_s = float(p("plate_move_timeout_s"))
        self._lost_target = []
        self._skipped_sliver = []
        # approach_body_clearance: the fruit seen this pick (one fruit per
        # view_reacquire_gate_m, the same "one fruit radius"), the locked
        # target's own latest detection, the trusses (loaded on first use)
        self._skipped_clearance = []
        self._fruit_map = AC.FruitMap(self.view_reacquire_gate_m)
        self._target_live_xyz = None
        self._truss = None
        self._lost_target_aborts = 0
        # topic -> [latest |F| N, consecutive samples over threshold, sim stamp]
        self._finger_load = {}
        self._skipped_contact = []
        self._contact_aborts = 0
        self._contact_load_warned = False

        self.q = None
        self._joint_stamp = -float("inf")
        self._joint_velocity = None
        self.converged = False
        self._started = False
        #: Fruit that have already used their one attempt this run. A fruit
        #: that fails is NOT retried: it is still hanging where it was, so it
        #: is still the nearest reachable one, and retrying it is how one
        #: awkward fruit used to end a whole campaign. Read by
        #: `_reachable_fruit`, written by `run`. Not persisted across runs --
        #: a skip is a statement about this attempt, not about the fruit.
        self._skipped = set()

        # ------------------------------------------------------------ outputs
        self.cmd = command_out.CommandPublisher(
            self, p("command_topic"), p("command_interface"))
        self.grip = self.create_publisher(
            Float64MultiArray, p("gripper_topic"), 1)
        # PLATE VELOCITY CONTROLLER for mobile base repositioning (Plan C)
        self.plate_cmd_pub = self.create_publisher(
            Float64MultiArray, "/plate_velocity_controller/commands", 1)
        self.plate_pose_sub = self.create_subscription(
            PoseStamped, "/plate/pose", self._on_plate_pose, 10,
            callback_group=self._grp)
        self._plate_pose = None
        # THE CARRY WELD, through a service rather than inline. This node does
        # not know or care how the fruit is held; it asks for a grasp and asks
        # for a release. If the service is absent -- rigid_carry:=false, or an
        # older bringup -- the call is skipped and the run proceeds on friction
        # alone, which is exactly the pre-D-42 behaviour. See D-42.
        self._weld_cli = self.create_client(
            AttachFruit, "/grasp/attach_fruit", callback_group=self._grp)
        self._welded = None
        self.en = self.create_publisher(
            Bool, "/%s_node/enable" % self.method, LATCHED)
        self.pub_result = self.create_publisher(String, "~/result", LATCHED)
        # Pipeline telemetry. `stage` is what the recorder timestamps and what
        # RViz prints, so every phase boundary has to be published even when
        # nothing else about the arm changed.
        self.pub_stage = self.create_publisher(String, "~/stage", LATCHED)
        self.pub_planned = self.create_publisher(Path, "~/planned_path", LATCHED)
        self.pub_executed = self.create_publisher(Path, "~/executed_path", LATCHED)
        self.pub_traj = self.create_publisher(
            JointTrajectory, "~/planned_trajectory", LATCHED)
        self.pub_target = self.create_publisher(
            PointStamped, "~/target_point", LATCHED)
        self.pub_timing = self.create_publisher(String, "~/timing", LATCHED)
        # FSM state markers for RViz visualization (Phase 8)
        self.pub_fsm_state = self.create_publisher(String, "~/fsm_state", LATCHED)
        self.pub_search_sweep = self.create_publisher(String, "~/search_sweep", LATCHED)
        # One JSON record per verification: the RUNTIME (sensor) verdict.
        # grasp_scorer logs its ground-truth score beside it.
        self.pub_grasp_verdict = self.create_publisher(String, "~/grasp_verdict", 10)
        # T3.5: one JSON record per bend-and-pull (AZ estimate, rotation made,
        # residual twist, roll/pitch/yaw changes), for the bag and E4
        self.pub_bend = self.create_publisher(String, "~/bend_pull", 10)
        self.pub_arm_select = self.create_publisher(String, p("arm_select_topic"), LATCHED)
        self.stage = "init"
        self.executed = Path()
        self.executed.header.frame_id = "base_link"

        # FAST PICK & PLACE STATE MACHINE (Phase 5) -- EXTENDED FOR FULL FSM (Phase 8)
        from enum import Enum
        class State(Enum):
            # Phase 1: Home / de-singularize
            HOME_DESINGULARIZE = "home_desingularize"
            VERIFY_NONSINGULAR = "verify_nonsingular"
            # Phase 2: Blob search
            BLOB_SEARCH = "blob_search"
            SEARCH_SWEEP = "search_sweep"
            # Phase 3: Candidate ranking
            CANDIDATE_RANKING = "candidate_ranking"
            # Phase 4: Hybrid IBVS+PBVS approach and pick
            COARSE_APPROACH = "coarse_approach"   # PBVS
            FINE_APPROACH = "fine_approach"       # IBVS
            GRASP = "grasp"                       # close gripper
            DETACH = "detach"                     # retreat + abscission
            VERIFY_GRASP = "verify_grasp"
            # Phase 5: Place
            QUERY_BUCKET = "query_bucket"         # re-query bucket position
            PLACE_APPROACH = "place_approach"     # approach bucket (outer_surface)
            PLACE_RELEASE = "place_release"       # release at bucket rim
            # Phase 6: Loop
            RETURN_INTERMEDIATE = "return_intermediate"  # safe intermediate pose
            # Error recovery
            RECOVER = "recover"

        self.State = State
        self.state = State.HOME_DESINGULARIZE
        self._state_start_time = 0.0
        self._state_times = {}          # accumulated time per state per cycle
        self._cycle_start_time = 0.0
        self._next_target = None        # pre-selected next target during transport
        self._transport_start_time = 0.0
        # FSM tracking
        self._pick_queue = []           # ranked candidates for this cycle
        self._pick_queue_idx = 0        # current index in pick queue
        self._search_sweep_count = 0    # current sweep step
        self._search_sweep_direction = 1  # +1 or -1
        self._current_target = None     # currently targeted fruit
        self._current_target_name = None
        self._current_target_xyz = None # current target position in base frame
        self._bucket_pose = None        # current bucket pose (re-queried each cycle)
        self._singularity_recovery_triggers = 0
        self._picks_attempted = 0
        self._picks_succeeded = 0       # grasps verified (sensor verdict)
        self._picks_placed = 0          # fruit released over the bucket (#20)
        self._cycle_times = []          # cycle times for summary

        # ------------------------------------------------------------- inputs
        # D-16 Option B phase 2: the arm's vocabulary, resolved once.
        self.joint_names = self._resolve_joints()

        self.create_subscription(JointState, "/joint_states", self._on_js, 1,
                                 callback_group=self._grp)
        self.create_subscription(Bool, "/%s_node/converged" % self.method,
                                 self._on_conv, 1, callback_group=self._grp)
        if self.pick_diagnostics:
            self.create_subscription(String, "/%s_node/state" % self.method,
                                     self._on_servo_state, 10, callback_group=self._grp)
        # D-88 / D-85: what the servo measured when it handed over
        self.create_subscription(String, "/%s_node/handoff" % self.method,
                                 self._on_handoff, 10, callback_group=self._grp)
        # GROUND TRUTH ONLY WHERE A MODE ASKS FOR IT (readiness T1.7). The
        # default run (fast_mode FSM, grasp_verify:=sensors, a detector) makes
        # every decision from sensors and does not subscribe to /sim/link_poses
        # at all; grasp_scorer and the recorder score it. The legacy verify,
        # the legacy cycles and target_source:=oracle are ground-truth modes by
        # construction and keep the cache.
        self.poses = LinkPoseCache(self) if self._uses_ground_truth() else None
        self.create_subscription(Float64MultiArray, p("pad_force_topic"),
                                 self._on_pad_force, 20, callback_group=self._grp)
        self.create_subscription(WrenchStamped, p("wrist_wrench_topic"),
                                 self._on_wrist, 50, callback_group=self._grp)
        for topic in p("contact_load_topics"):
            self._finger_load[topic] = [0.0, 0, None]
            self.create_subscription(
                WrenchStamped, topic,
                lambda m, t=topic: self._on_finger_load(t, m), 20,
                callback_group=self._grp)

        ok, detail = self.cmd.verify_against_controller_manager()
        if not ok:
            raise RuntimeError(
                "command interface refused: %s. Publishing the wrong units "
                "here commands rad/s where radians were meant." % detail)
        self.get_logger().info("command interface: %s -> %s (%s)"
                               % (p("command_interface"), p("command_topic"),
                                  detail))
        self._init_active_perception()

    # ------------------------------------------------------------- callbacks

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
        if self.grip_joint in idx:
            self._grip_samples.append((self._now(), float(m.position[idx[self.grip_joint]])))
        why = V.joint_vocabulary_error(m.name, self.joint_names)
        if why:
            # Throttled, not silent. See vs_common.joint_vocabulary_error.
            # This node blocks its worker thread on self.q, so without this the
            # whole sequence stalls at "waiting" with nothing in the log.
            self.get_logger().warn("sequencer: %s" % why,
                                   throttle_duration_sec=5.0)
            return
        q = np.array([m.position[idx[j]] for j in self.joint_names])
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if not np.all(np.isfinite(q)) or stamp <= self._joint_stamp:
            return
        if len(m.velocity) == len(m.name):
            self._joint_velocity = np.array([m.velocity[idx[j]] for j in self.joint_names])
        elif self.q is not None and stamp > self._joint_stamp:
            self._joint_velocity = (q-self.q)/(stamp-self._joint_stamp)
        self.q, self._joint_stamp = q, stamp

    def _on_pad_force(self, m):
        if len(m.data) >= 2:
            self._pad_samples.append((self._now(), [float(m.data[0]), float(m.data[1])]))

    def _on_wrist(self, m):
        f = m.wrench.force
        self._wrist_samples.append((self._now(), (float(f.x), float(f.y), float(f.z))))

    def _sensor_verdict(self):
        """(held, detail): grasp_check over the last verify_window_s of sensors.

        Thresholds are derived per call from robot_description (finger
        thickness, effort limit), CLOSED and the servo's fruit radius prior.
        """
        if not getattr(self, "_robot_xml", None):
            return False, "no robot_description received: cannot derive thresholds"
        try:
            half, effort = grasp_check.finger_geometry_from_urdf(
                self._robot_xml, self.finger_link, self.grip_joint)
        except ValueError as exc:
            return False, "robot_description: %s" % exc
        if self._fruit_radius_m is None:
            self._fruit_radius_m = self._servo_param(
                "fruit_radius_m", 0.0, node=self.detector_node)
        gap_min, force_min = grasp_check.thresholds(
            self.grip_closed, self._fruit_radius_m, half, effort)
        t0 = self._now() - self.verify_window_s
        grip = [v for t, v in list(self._grip_samples) if t >= t0]
        pads = [v for t, v in list(self._pad_samples) if t >= t0]
        held, detail = grasp_check.sensor_grasp_verdict(grip, pads, gap_min, force_min,
                                                        use_gap=self.grasp_gap_gate)
        wrist = [w for t, w in list(self._wrist_samples) if t >= t0]
        delta = grasp_check.wrist_load_delta(self._wrist_before, wrist)
        self._last_wrist_delta = delta
        ok_w, det_w = grasp_check.wrist_term(delta, self.wrist_min_N, self.grasp_wrist_gate)
        return held and ok_w, "%s; %s (window %.2f s: %d finger, %d pad, %d wrist samples; " \
            "R_prior %.4f m)" % (detail, det_w, self.verify_window_s, len(grip), len(pads),
                                 len(wrist), self._fruit_radius_m)

    def _publish_grasp_verdict(self, held, detail, source):
        self.pub_grasp_verdict.publish(String(data=json.dumps(dict(
            t=self._now(), pick=self._picks_attempted, target_id=str(self._current_target),
            target_base_m=[float(v) for v in self._current_target_xyz]
            if self._current_target_xyz is not None else None,
            source=source, held=bool(held), detail=detail,
            wrist_load_delta_N=self._last_wrist_delta, wrist_min_N=self.wrist_min_N))))

    def _close_grip(self):
        """Close on the fruit: command the closed position and let the finger
        actuator's effort limit cap the force (readiness T2.4: 5.0 N, set in
        potato_arm.urdf.xacro grip_force_max_n). A position hold at a force
        target was tried first and lost both grasped fruit in the detach pull."""
        # T3.8: the wrist load just before the close (empty jaw) is the baseline
        t0 = self._now() - self.verify_window_s
        self._wrist_before = [w for t, w in list(self._wrist_samples) if t >= t0]
        self._send_grip(self.grip_closed)
        self._sleep(self.grip_settle_s)

    def _confirm_release(self):
        """D-110: hold at the drop pose until the wrist load cell shows the
        released fruit gone, capped at place_release_confirm_max_s.

        Added load = median |F| over the last place_release_confirm_window_s
        minus the empty-jaw baseline taken just before the close (the same
        magnitude rule as grasp_check.wrist_load_delta, so the gripper's own
        weight cancels in any orientation). Gone = added load below
        place_release_confirm_frac x fruit weight (cultivar mass x g).
        A cap reached is logged and the place proceeds: this only waits.
        """
        if self.place_release_confirm_max_s <= 0.0:
            return
        thr = self.place_release_confirm_frac * cultivar.fruit_mass_kg() * 9.81
        t0 = self._now()
        delta = None
        while rclpy.ok():
            t = self._now()
            win = [w for ts, w in list(self._wrist_samples)
                   if ts >= t - self.place_release_confirm_window_s]
            delta = grasp_check.wrist_load_delta(self._wrist_before, win)
            if delta is not None and delta < thr:
                self.get_logger().info(
                    "place: release confirmed (D-110): wrist added load %+.3f N < %.3f N "
                    "(%.2f x fruit weight) after %.2f s extra wait (cap %.1f s; %d samples)"
                    % (delta, thr, self.place_release_confirm_frac, t - t0,
                       self.place_release_confirm_max_s, len(win)))
                return
            if t - t0 >= self.place_release_confirm_max_s:
                self.get_logger().warn(
                    "place: release NOT confirmed (D-110): wrist added load %s >= %.3f N "
                    "(%.2f x fruit weight) at the %.1f s cap (baseline %d, window %d samples); "
                    "proceeding" % ("none" if delta is None else "%+.3f N" % delta, thr,
                                    self.place_release_confirm_frac,
                                    self.place_release_confirm_max_s,
                                    len(self._wrist_before), len(win)))
                return
            self._hold_still(0.05)

    def _release_after_fail(self, why):
        """Defect #16: never start the next candidate with the fingers closed."""
        if not self.release_on_fail:
            return
        self._send_grip(self.grip_open)
        self._sleep(self.grip_settle_s)
        self.get_logger().info("release_on_fail: fingers opened after %s" % why)

    def _on_handoff(self, m):
        try:
            self._handoff = json.loads(m.data)
        except ValueError:
            self._handoff = None

    def _handoff_point(self):
        """D-88: (xyz base_link, detail) of the fruit centre as the servo saw
        it at the hand-off, or (None, why). Pixel through the camera pose the
        law used; range = what the law used (Z_used_m: stereo, fused or the
        radius with the R in use), else depth, else radius."""
        h = self._handoff
        if not h:
            return None, "no hand-off record"
        Z = h.get("Z_used_m") or h.get("Z_depth_m") or h.get("Z_radius_m")
        if not Z or Z <= 0.0:
            return None, "hand-off carries no range"
        ray = np.array([(h["u"] - h["cx"]) / h["fx"], (h["v"] - h["cy"]) / h["fy"], 1.0])
        p = np.asarray(h["cam_p_base"], float) + np.asarray(h["cam_R_base"], float) @ (Z * ray)
        return p, "range %.4f m from %s, R %.4f m" % (
            Z, h.get("range_source", "depth" if h.get("Z_depth_m") else "radius"),
            h.get("R_used_m", float("nan")))

    def _lateral_handoff(self, p_h, p_ranked, jaw0):
        """Implements Eq. (66) (D-93): the hand-off point's offset across the
        tool axis a, at the ranked point's depth along it,
            p = p_r + (I - a a^T)(p_h - p_r).
        Returns (point, detail) with both depths logged against each other."""
        a = np.asarray(K.tool_axis(self.q), float)
        a = a / np.linalg.norm(a)
        p_h, p_r = np.asarray(p_h, float), np.asarray(p_ranked, float)
        e = p_h - p_r
        along = float(e @ a)
        p = p_r + e - along * a
        return p, ("lateral only: hand-off depth %.4f m vs ranked %.4f m along the tool axis "
                   "(hand-off - ranked %+.4f m dropped)"
                   % (float((p_h - jaw0) @ a), float((p_r - jaw0) @ a), along))

    def _radius_now(self):
        """The fruit radius the sequencer's own geometry should use: this
        pick's held R_hat with radius_adapt, else the cultivar prior."""
        if self.radius_adapt and self._target_radius_m:
            return float(self._target_radius_m)
        return float(self._fruit_radius_m or cultivar.fruit_radius_m())

    def _on_conv(self, m):
        self.converged = bool(m.data) and getattr(self, "_servo_owned", False)

    def _on_servo_state(self, msg):
        self._last_servo_state = (self._now(), msg.data)
        match = re.search(r"e_uv=\(([+-]?[\d.]+),([+-]?[\d.]+)\)px e_r=([+-]?[\d.]+)px", msg.data)
        if match:
            self._last_servo_error = (self._now(), [float(v) for v in match.groups()])

    # ---------------------------------------------------------------- helpers
    def _now(self):
        """SIM seconds. Never the wall clock -- see the port notes."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _sleep(self, sec):
        """Sleep `sec` SIM seconds.

        A wall-clock sleep would be wrong by the reciprocal of the real-time
        factor, which on this world is between 3x and 20x depending on the
        camera rate. Implemented as a poll on the sim clock rather than
        rclpy's Rate because it must remain interruptible by shutdown.
        """
        t0 = self._now()
        while rclpy.ok() and self._now() - t0 < sec:
            threading.Event().wait(0.005)

    def _hold_still(self, sec):
        """Wait `sec` SIM seconds while actively COMMANDING THE ARM TO STOP.

        A VELOCITY CONTROLLER WITH NO COMMAND DOES NOT STOP. It holds the last
        velocity it was given. `_sleep` only waits, so every settle after a
        motion leg left `arm_velocity_controller` running on its final
        command -- the arm coasted, uncommanded, for the whole settle.

        MEASURED on the advance: 0.0744 m travelled against 0.0650 m
        commanded, +14.5%, with arrive_settle_s = 1.5 sim s of silence between
        the reference reaching its target and the endpoint correction taking
        over. That overshoot drives the jaw PAST the fruit centre, which on a
        0.020-0.047 m fruit is enough to push it off the pedicel on its own.

        Publishing q_new == q gives (q_new - q)/dt = 0, i.e. an explicit zero
        velocity, through the same CommandPublisher the motion legs use, so
        the units can never disagree with them.
        """
        t0 = self._now()
        dt = 1.0 / max(1e-6, self.rate_hz)
        while rclpy.ok() and self._now() - t0 < sec:
            q = np.asarray(self.q, float)
            self.cmd.publish(q, q, dt)
            self._sleep(dt)

    def _tick(self, hz):
        """One control period at `hz`, in sim time."""
        self._sleep(1.0 / max(1e-6, hz))

    def _jaw_step(self, q, dx):
        """Joint step for a jaw displacement dx (base frame), Eq. (15b): the
        damped inverse of the 3x4 jaw Jacobian with joints driving into a
        limit faded out (D-68)."""
        J = K.jacob_jaw(q, self.gripper_len)
        Jp, w = V.limit_avoiding_pinv(J, dx, np.asarray(q, float)[:4], 0.02,
                                      self.cmd.margin, self.joint_limit_zone_rad,
                                      V.LIMITS[:4])
        if np.any(w < 1.0):
            self.get_logger().info(
                "jaw step: joint-limit weighting w=%s (q=%s, zone %.2f rad)"
                % (np.round(w, 2).tolist(), np.round(np.asarray(q, float)[:4], 3).tolist(),
                   self.joint_limit_zone_rad), throttle_duration_sec=2.0)
        return Jp @ dx

    def _uses_ground_truth(self):
        """True only for the modes that are ground-truth modes by construction."""
        return (self.grasp_verify == "legacy" or not self.fast_mode
                or self.target_source == "oracle")

    def _fruit_poses(self):
        """{name: world xyz} for every spawned fruit still in the scene.

        EMPTY when this node runs without ground truth (the default; see
        _uses_ground_truth): callers then log no displacements.

        WORLD frame. jaw_position() is BASE frame. The success metric only ever
        differences fruit poses against each other so it never cared, but
        anything comparing the two directly must subtract base_z_world -- the
        arm sits that far up the pedestal.
        """
        out = {}
        if self.poses is None:
            return out
        for n, p in self.poses.matching(self.fruit_prefix).items():
            # REJECT VISUALS AND OTHER NON-BODIES. The bridged pose stream
            # carries every entity, including `<visual>` elements, and the
            # bench scene's toy plant owns one called `fruit_visual` that sits
            # at the WORLD ORIGIN. A bare prefix scan picks it up and the
            # sequencer then scores its grasp against a fruit it believes is at
            # (0, 0, 0) -- MEASURED on `scene:=bench`, which logged
            # "fruit at start: {'fruit_visual': [0.0, 0.0, 0.0]}" and would have
            # called any retreat a success, since anything moves more than a
            # thing that is not there.
            if n.endswith("_visual") or n.endswith("_collision"):
                continue
            out[n] = np.asarray(p, float)
        if not out and self.poses.matching(self.fruit_prefix):
            # Loud, once, with both sides named. An empty crop after a
            # non-empty prefix match means the scene names its fruit some other
            # way -- which is true of `scene:=bench`, whose fruit is a welded
            # LINK called `fruit` inside three separate plant models and cannot
            # be picked at all. Failing here beats scoring against a phantom.
            self.get_logger().error(
                "no pickable fruit: every entity matching %r is a visual or a "
                "collision. This scene has no independent fruit MODELS -- the "
                "bench world welds its fruit into the plant, so nothing here "
                "can be grasped. Use scene:=bio, which spawns detachable "
                "fruit." % self.fruit_prefix,
                throttle_duration_sec=30.0)
        return out

    def _enable(self, on):
        # Hand the arm over BEFORE enabling the servo, and take it back on
        # disable; the arbiter zeroes the controller at each switch.
        self.pub_arm_select.publish(String(data="servo" if on else "sequencer"))
        self.en.publish(Bool(data=on))

    def _weld(self, fruit, attach):
        """Ask grasp_attach_node to weld/release. Never fatal on its own.

        A missing service is NOT an error: rigid_carry:=false does not start
        the node, and the run should then behave exactly as it did before the
        weld existed. But the outcome IS logged with the reason the node gave,
        because a weld that silently did not form presents as a fruit that
        slides out under acceleration three legs later.
        """
        if not self._weld_cli.service_is_ready():
            if not self._weld_cli.wait_for_service(timeout_sec=2.0):
                self.get_logger().warn(
                    "grasp weld: /grasp/attach_fruit unavailable, %s of %s "
                    "skipped - the carry runs on friction alone"
                    % ("attach" if attach else "release", fruit))
                return False
        req = AttachFruit.Request()
        req.fruit = fruit or ""
        req.attach = bool(attach)
        fut = self._weld_cli.call_async(req)
        end = self.get_clock().now().nanoseconds + self.weld_timeout_s * 1e9
        while rclpy.ok() and not fut.done() and \
                self.get_clock().now().nanoseconds < end:
            self._sleep(0.05)
        if not fut.done():
            self.get_logger().error(
                "grasp weld: %s of %s timed out after %.1f s (weld_timeout_s)"
                % ("attach" if attach else "release", fruit, self.weld_timeout_s))
            return False
        r = fut.result()
        # One call site per severity: rclpy raises "Logger severity cannot be
        # changed between calls" when one site logs at two levels, which killed
        # the worker on a failed attach followed by a good release (MEASURED
        # 2026-10-29, Report_results/T1/P1_check_seed2).
        detail = "grasp weld %s: %s" % ("attach" if attach else "release", r.detail)
        if r.ok:
            self.get_logger().info(detail)
        else:
            self.get_logger().error(detail)
        # The attach node reports what it actually holds: with no fruit named
        # it welds whichever fruit is in the jaw (simulator plumbing).
        self._welded = (r.holding or fruit) if (attach and r.ok) else None
        return r.ok

    def _set_stage(self, name, detail=""):
        # Keep the existing fine-grained recorder stages while maintaining one
        # logical state for the entire worker (critical phases never search).
        logical = {"advance": "grasp", "close": "grasp", "retreat": "detach",
                   "lift": "place", "plan_place": "place", "carry": "place",
                   "release": "place", "return_home": "search_next", "done": "done",
                   "harvest_done": "done"}.get(name, name)
        if hasattr(self, "ap") and self.ap.state != name:
            self.ap.state = logical
        self.stage = name
        self.pub_stage.publish(String(data="%s|%s" % (name, detail)))
        self.get_logger().info("sequencer stage: %s%s"
                               % (name, (" (%s)" % detail) if detail else ""))

    def _jaw_pose(self, q):
        p = K.jaw_position(q, self.gripper_len)
        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (
            float(p[0]), float(p[1]), float(p[2]))
        ps.pose.orientation.w = 1.0
        return ps

    def _point(self, p):
        ps = PointStamped()
        ps.header.frame_id = "base_link"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.point.x, ps.point.y, ps.point.z = (float(p[0]), float(p[1]),
                                              float(p[2]))
        return ps

    def _record_executed(self):
        """One sample of where the jaw REALLY is, appended every control tick.

        Built from the measured joint state, not the command, so the executed
        path shows the controller's tracking error against the planned path
        rather than redrawing the plan."""
        if self.q is None:
            return
        self.executed.header.stamp = self.get_clock().now().to_msg()
        self.executed.poses.append(self._jaw_pose(self.q))
        # Republishing a growing Path every tick is wasteful; every 5th keeps
        # RViz smooth without flooding the machine.
        if len(self.executed.poses) % 5 == 0:
            self.pub_executed.publish(self.executed)

    def _send_q(self, q):
        """Command an absolute joint vector.

        PRESERVE THE ROLL. wrist_rot is not commanded here: ibvs_node resolves
        grasp roll into q5 through its null-space projector, and snapping it
        back to zero would undo the alignment between the servo converging and
        the advance starting.

        The payload goes through CommandPublisher, which converts this absolute
        setpoint into the units the LIVE controller reads -- a velocity
        (q_new - q)/dt against the measured pose for the benchmark's
        JointGroupVelocityController. dt is the control period, which is what
        the setpoint was computed for.
        """
        roll = float(self.q[4]) if np.size(self.q) > 4 else 0.0
        q_new = np.asarray(list(np.asarray(q, float)[:4]) + [roll], float)
        self.cmd.publish(np.asarray(self.q, float), q_new, 1.0 / self.rate_hz)

    def _send_q_roll(self, q5):
        """Command all FIVE joints, roll included (the bend-and-pull leg only;
        _send_q keeps the roll on purpose)."""
        self.cmd.publish(np.asarray(self.q, float), np.asarray(q5, float), 1.0 / self.rate_hz)

    def _bend_pull(self, jaw_close, approach):
        """T3.5: retreat, then the sideways bend about the estimated AZ, then hold.

        Returns (ok, detail). A bend cut short by the arm's reach still holds
        and returns ok: the grasp is verified from the sensors next, as after a
        straight retreat, and the detail says how far it got.
        """
        ok, why = self._move_jaw_to(jaw_close - self.bend_pull_retreat_m * approach,
                                    self.advance_speed)
        if not ok:
            return False, "bend_pull retreat: %s" % why
        R = self._fruit_radius_m or None
        lever = cultivar.pedicel_lever_m(R)
        az = BP.az_estimate(jaw_close, lever)
        q0 = np.asarray(self.q, float).copy()
        qs, rots, res, why = BP.plan_side_arc(q0, az, self.bend_pull_bend_rad,
                                              self.bend_pull_step_rad, self.bend_pull_side,
                                              self.gripper_len)
        rho = float(np.linalg.norm(K.jaw_position(q0, self.gripper_len) - az))
        t0 = self._now()
        if qs:
            # the jaw moves at advance_speed along the arc: omega = v / rho
            ticks = max(1, int(np.ceil(self.bend_pull_step_rad * rho / max(self.advance_speed, 1e-6)
                                       * self.rate_hz)))
            prev = q0
            for q in qs:
                for k in range(1, ticks + 1):
                    self._send_q_roll(prev + (q - prev) * (k / ticks))
                    self._record_executed()
                    self._tick(self.rate_hz)
                prev = q
            self._hold_still(self.bend_pull_hold_s)
        q1 = np.asarray(self.q, float)
        rec = dict(t_start=t0, t_end=self._now(), az_est=az.tolist(), lever_m=lever, rho_m=rho,
                   target_deg=float(np.degrees(self.bend_pull_bend_rad)),
                   commanded_deg=float(np.degrees(rots[-1])) if rots else 0.0,
                   residual_twist_deg_max=float(np.degrees(max(res))) if res else 0.0,
                   side=self.bend_pull_side, plan=why,
                   roll_change_deg=float(np.degrees(q1[4] - q0[4])),
                   pitch_change_deg=float(np.degrees(BP.pitch(q1) - BP.pitch(q0))),
                   base_yaw_change_deg=float(np.degrees(q1[0] - q0[0])))
        self.pub_bend.publish(String(data=json.dumps(rec)))
        self.get_logger().info(
            "bend_pull: turned %.1f of %.1f deg about the AZ estimate %s (lever %.4f m, "
            "radius %.4f m), residual twist <= %.1f deg, roll %+.1f deg, plan: %s"
            % (rec["commanded_deg"], rec["target_deg"], np.round(az, 4), lever, rho,
               rec["residual_twist_deg_max"], rec["roll_change_deg"], why))
        if not qs:
            return True, "bend_pull: no arc (%s); straight retreat only" % why
        return True, "bend_pull %.1f deg" % rec["commanded_deg"]

    def _send_grip(self, x):
        self.grip.publish(Float64MultiArray(data=[x, x]))

    def _servo_param(self, name, default, timeout_s=5.0, node=None):
        """Read one parameter off the RUNNING servo node.

        ROS 2 has no global parameter server, so the ROS 1
        `rospy.get_param("/ibvs_node/pregrasp_jaw_dist_m")` has no direct
        translation. The COUPLING it created is deliberate and is preserved:
        the advance distance must be the same number the servo law placed its
        goal with, or the two drift apart silently. So this asks the servo node
        itself.

        On failure it returns the default and says so at WARN with the value
        used -- a silent default here would reintroduce exactly the drift the
        shared parameter was introduced to prevent.
        """
        from rcl_interfaces.srv import GetParameters
        node = node or "/%s_node" % self.method
        cli = self.create_client(GetParameters,
                                 "%s/get_parameters" % node,
                                 callback_group=self._grp)
        if not cli.wait_for_service(timeout_sec=timeout_s):
            self.get_logger().warn(
                "no %s/get_parameters after %.0f s; using %s=%r from "
                "this node's own default. If %s disagrees, the value used "
                "here will not match the one it runs with."
                % (node, timeout_s, name, default, node))
            return default
        req = GetParameters.Request()
        req.names = [name]
        fut = cli.call_async(req)
        # The executor is spinning on another thread, so this must NOT call
        # spin_until_future_complete -- that would try to spin a second time.
        if not fut.done():
            ev = threading.Event()
            fut.add_done_callback(lambda _f: ev.set())
            ev.wait(timeout_s)
        res = fut.result()
        if res is None or not res.values or res.values[0].type == 0:
            self.get_logger().warn(
                "%s has no parameter %r; using %r"
                % (node, name, default))
            return default
        return res.values[0].double_value

    # ----------------------------------------------------------- planned legs
    def _plan_to(self, q_goal, what, q_start=None):
        """arm_kin.plan + validate between the CURRENT pose and q_goal.

        This is the workspace's own planner -- quintic-smoothed, velocity
        limited, and range-checked against BOTH the joint limits and the
        PCA9685 tick map before a single point is sent. It is used for the
        transit legs (carry and return) rather than the resolved-rate
        integrator that flies the approach, because those legs are long,
        unconstrained by the camera, and are exactly what a joint-space planner
        is good at. The approach still uses _move_jaw_to: a planned joint path
        would not hold the straight Cartesian line the grasp needs.
        """
        q_now = np.asarray(self.q if q_start is None else q_start, float)[:4]
        traj, total_s, _ = K.plan([q_now, np.asarray(q_goal, float)[:4]],
                                  vmax=self.plan_vmax,
                                  rate_hz=self.plan_rate_hz)
        report = K.validate(traj, self.gripper_len)
        # JOINT limits are refused; TICK violations are only warned about.
        # validate() checks both because on hardware a bad tick is silently
        # clamped by the firmware, but the tick map is the inherited hand fit
        # nobody has measured (see arm_ticks.py), and the simulator has no
        # PCA9685 at all -- so refusing a simulated motion on it would block
        # reachable poses for a reason that does not exist in this scene.
        if report["limit_violations"]:
            return None, 0.0, "%s: planner refused, joint limits (%s)" % (
                what, "; ".join("step %d %s %.1fdeg" % v
                                for v in report["limit_violations"][:3]))
        if report["tick_violations"] and self.plan_check_ticks:
            return None, 0.0, "%s: planner refused, servo ticks (%s)" % (
                what, "; ".join(str(v) for v in report["tick_violations"][:3]))
        if report["tick_violations"]:
            self.get_logger().warn(
                "%s: %d points outside the (unmeasured) tick map - ignored in "
                "sim, would matter on hardware"
                % (what, len(report["tick_violations"])))
        return traj, total_s, "ok"

    def _publish_plan(self, traj):
        """Planned joint trajectory -> a Cartesian jaw path RViz can draw."""
        path = Path()
        path.header.frame_id = "base_link"
        path.header.stamp = self.get_clock().now().to_msg()
        jt = JointTrajectory()
        jt.header = path.header
        jt.joint_names = list(self.joint_names)
        for i, qq in enumerate(traj):
            path.poses.append(self._jaw_pose(np.asarray(qq, float)))
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in qq]
            sec = i / float(self.plan_rate_hz)
            pt.time_from_start.sec = int(sec)
            pt.time_from_start.nanosec = int((sec % 1.0) * 1e9)
            jt.points.append(pt)
        self.pub_planned.publish(path)
        self.pub_traj.publish(jt)

    def _execute(self, traj):
        """Stream a planned trajectory, guarding every point the same way the
        servo legs do -- a plan that validated can still be refused here if the
        camera bar would sweep the pedestal on the way."""
        for qq in traj:
            if not rclpy.ok():
                return False, "shutdown"
            q_new, ok, why = V.safe_step(self.q, np.asarray(qq, float)[:4]
                                         - np.asarray(self.q, float)[:4],
                                         self.plan_vmax / self.plan_rate_hz)
            if not ok:
                return False, why
            self._send_q(np.asarray(qq, float))
            self._record_executed()
            self._tick(self.plan_rate_hz)
        return True, "ok"

    # -------------------------------------------------------- Cartesian legs
    def _on_finger_load(self, topic, msg):
        f = msg.wrench.force
        n = float(np.sqrt(f.x * f.x + f.y * f.y + f.z * f.z))
        rec = self._finger_load[topic]
        rec[0] = n
        rec[1] = rec[1] + 1 if n > self.contact_abort_threshold else 0
        rec[2] = self._now()
        if self._trip_peak is not None and n > self._trip_peak:
            self._trip_peak = n
        # TRIP HERE, at the load cell's 200 Hz, not at the next control tick:
        # waiting for the worker's 20 Hz check let the force run on for up to
        # 50 ms. The hold is a zero-velocity command at the measured pose; the
        # worker sees _guard_trip before it sends anything else.
        if (self._guard_armed and self._guard_trip is None
                and rec[1] >= self.contact_abort_samples):
            self._guard_trip = (n, topic, rec[2])
            self._trip_peak = n
            self._send_q(np.asarray(self.q, float)[:4])

    def _contact_load(self):
        """(tripped, peak N, topic) from the finger load cells, right now."""
        now, tripped, peak, where = self._now(), False, 0.0, None
        for topic, (n, over, stamp) in self._finger_load.items():
            if stamp is None or now - stamp > self.contact_load_timeout_s:
                if not self._contact_load_warned:
                    self._contact_load_warned = True
                    self.get_logger().warn(
                        "contact guard: no fresh load on %s (last %s); the "
                        "advance is NOT protected on that finger"
                        % (topic, "never" if stamp is None
                           else "%.2f s ago" % (now - stamp)))
                continue
            if n > peak:
                peak, where = n, topic
            tripped = tripped or over >= self.contact_abort_samples
        return tripped, peak, where

    def _contact_abort(self):
        """Stop the arm if a finger is loaded. Returns the refusal text or None."""
        trip = self._guard_trip
        if trip is not None:
            self._send_q(np.asarray(self.q, float)[:4])
            return ("contact_abort: %.2f N at trip on %s > %.2f N (load callback)"
                    % (trip[0], trip[1], self.contact_abort_threshold))
        tripped, peak, where = self._contact_load()
        if not tripped:
            return None
        self._send_q(np.asarray(self.q, float)[:4])
        self._trip_peak = peak   # armed: the callback keeps the running max
        return ("contact_abort: %.2f N at trip on %s > %.2f N"
                % (peak, where, self.contact_abort_threshold))

    def _move_jaw_to(self, target, speed, follow_line=False, contact_abort=False,
                     slow_zone=0.0, slow_speed=None):
        """Guarded wrapper: arms the load-callback trip for this leg only and
        reports what the jaw actually did inside the slow zone."""
        self._guard_trip = None
        self._guard_armed = bool(contact_abort)
        self._slow_log = []
        try:
            ok, why = self._move_jaw_to_impl(target, speed, follow_line, contact_abort,
                                             slow_zone, slow_speed)
        finally:
            self._guard_armed = False
        if self._slow_log:
            self._log_slow_zone(why)
        return ok, why

    def _log_slow_zone(self, why):
        """One line: measured jaw speed and reference lead in the slow zone."""
        rows = np.array(self._slow_log)   # t, speed m/s, lead m, load N
        tail = " ".join("[%.3fs v=%.4f lead=%.4f F=%.2f]" % tuple(r) for r in rows[-5:])
        self.get_logger().info(
            "SLOW_ZONE %d ticks: measured jaw speed mean %.4f max %.4f m/s "
            "(approach_slow_speed %.4f); reference lead max %.4f m; exit: %s; "
            "last ticks %s"
            % (len(rows), rows[:, 1].mean(), rows[:, 1].max(),
               self.approach_slow_speed, rows[:, 2].max(), why, tail))

    def _move_jaw_to_impl(self, target, speed, follow_line=False, contact_abort=False,
                          slow_zone=0.0, slow_speed=None):
        """Straight-line jaw motion, resolved-rate. Used for the open-loop legs.

        Deliberately NOT arm_kin.ik(): a fresh IK solution can jump to a
        different elbow branch between ticks and swing the arm through the
        plant. Integrating the jaw Jacobian keeps the posture continuous, which
        is what an approach into foliage needs.

        IT INTEGRATES THE REFERENCE, NOT THE MEASUREMENT, and that distinction
        is the whole reason the leg works. It used to recompute dq from the
        MEASURED pose every tick, which quietly made this "open-loop" leg a
        closed-loop Cartesian controller running on a lagging signal. Measured
        on a converged pre-grasp: the jaw closed to 18.7 mm of the target and
        then RECEDED -- 24.3, 18.7, 26.9, 34.6, 41.1, 50.6 mm -- while base_y
        drifted a full radian on a 65 mm move. Same start, same target,
        integrated open-loop against exact kinematics: reached in 68 ticks.

        Two guards remain. The reference integration stops if clamping pins it
        (a genuinely unreachable target), and there is a hard deadline. Both
        matter: the leg previously had NO bound at all, so an unreachable
        target span forever with all four joints against their stops.
        """
        t0 = self._now()
        q_ref = np.asarray(self.q, float)[:4].copy()

        # PATH FOLLOWING, NOT POINT-TO-POINT, WHEN THE LINE ITSELF MATTERS.
        #
        # Aiming every tick at the far ENDPOINT does not produce a straight
        # line. The damped pseudo-inverse guarantees convergence to the target,
        # not the route taken to it, and with damping 0.02 on this arm the
        # route bows badly. MEASURED on the advance leg of a real run: the
        # REFERENCE deviated 0.0145 m perpendicular from its own chord, with a
        # 0.0174 m excursion in jaw z, and the arm's tracking error roughly
        # doubled that to 0.0340 m measured. The move was executed almost
        # entirely by base_y (0.77 rad) while elbow_y moved 0.04 rad, which is
        # a single joint sweeping an ARC.
        #
        # THAT IS WHY THE APPROACH KNOCKS FRUIT OFF. The jaw gap was 0.060 m
        # when this was measured (0.081 m since 2026-09-08, D-43) and the fruit
        # are 0.020-0.047 m across, packed on one truss, so a 0.034 m bow
        # guarantees a finger meets a neighbour. A WIDER JAW MAKES THIS WORSE,
        # not better: the fingers sweep a larger arc through the neighbours. MEASURED in the same run:
        # three fruit detached DURING the advance at 9.57, 10.3 and 10.71 N
        # against a 9.0 N threshold, before the jaws ever closed. The servo is
        # not at fault - it converged to 0.8 px, which at Z 0.229 m is 0.52 mm.
        #
        # With follow_line the reference chases a via-point that slides along
        # the chord at `speed`, so it is corrected back ONTO the line every
        # tick instead of only toward its end. The endpoint correction below is
        # unchanged and still closes the last millimetres on the measurement.
        p_start = K.jaw_position(q_ref, self.gripper_len)
        chord = np.asarray(target, float) - p_start
        L_line = float(np.linalg.norm(chord))
        u_line = chord / L_line if L_line > 1e-9 else np.zeros(3)
        s_line = 0.0

        while rclpy.ok():
            if contact_abort:
                why = self._contact_abort()
                if why:
                    return False, why
            jaw = K.jaw_position(q_ref, self.gripper_len)
            q_meas = np.asarray(self.q, float)[:4].copy()
            jaw_meas = K.jaw_position(self.q, self.gripper_len)
            # SLOW ZONE: entered when EITHER the reference or the measured jaw
            # is inside it. Slowing the reference alone does NOT slow the arm:
            # the velocity controller is sent (q_ref - q_measured)/dt, so a
            # reference that has run ahead keeps the real jaw moving at
            # lead/dt whatever the step. Inside the zone the reference is
            # therefore RE-ANCHORED on the measured joints every tick, which
            # makes the commanded jaw speed exactly step*rate = slow_speed.
            v = speed
            in_zone = slow_speed is not None and min(
                float(np.linalg.norm(target - jaw)),
                float(np.linalg.norm(target - jaw_meas))) <= slow_zone
            if in_zone:
                v = min(speed, slow_speed)
                now = self._now()
                prev = getattr(self, "_slow_prev", None)
                jaw_v = (float(np.linalg.norm(jaw_meas - prev[1])) / max(1e-6, now - prev[0])
                         if prev is not None and self._slow_log else 0.0)
                self._slow_prev = (now, jaw_meas)
                self._slow_log.append((now, jaw_v, float(np.linalg.norm(jaw - jaw_meas)),
                                       self._contact_load()[1]))
                q_ref, jaw = q_meas, jaw_meas
                if follow_line and L_line > 1e-9:
                    s_line = float(np.clip((jaw_meas - p_start) @ u_line, 0.0, L_line))
            step = min(v / self.rate_hz, max(1e-9, float(np.linalg.norm(target - jaw))))
            if follow_line and L_line > 1e-9:
                s_line = min(L_line, s_line + step)
                aim = p_start + s_line * u_line
            else:
                aim = target
            e = aim - jaw
            dist = float(np.linalg.norm(target - jaw))
            if dist < 0.001:
                break
            if self._now() - t0 > self.move_timeout_s:
                return False, "timed out %.3f m short" % dist
            e_n = float(np.linalg.norm(e))
            if e_n < 1e-9:
                continue
            dq = self._jaw_step(q_ref, e / e_n * min(step, e_n))
            q_new, ok, why = V.safe_step(q_ref, dq, 0.02)
            if not ok:
                return False, why
            if np.max(np.abs(q_new - q_ref)) < 1e-9:
                return False, "stalled %.3f m short (joint limit)" % dist
            q_ref = q_new
            if contact_abort and self._guard_trip is not None:
                return False, self._contact_abort()
            self._send_q(q_ref)
            self._record_executed()
            self._tick(self.rate_hz)

        # ENDPOINT CORRECTION, closed on the MEASURED jaw.
        # The open-loop integration above gets the PATH right; it does not get
        # the endpoint right, because the controller has a steady-state
        # tracking error. Measured: the reference arrived exactly on target
        # while the real jaw was still 0.024 m away -- enough to miss a 40 mm
        # fruit. So the last few millimetres are closed on the measurement,
        # where the motion is small enough that per-joint tracking differences
        # can no longer bend the path.
        #
        # THIS LEG NEEDS THE SAME STALL GUARD AS THE OPEN-LOOP ONE ABOVE, and
        # for a sharper reason: it closes on the MEASUREMENT, so when the
        # target is unreachable it does not merely sit still -- it keeps
        # commanding fresh motion away from a target it can never reach, and
        # the arm sweeps the scene while it does so. MEASURED on an IBVS run
        # whose target sat ~15 mm PAST the fruit: base_y walked to its stop,
        # the jaw dived below the mounting plane, and all three fruit were
        # knocked off the plant before the deadline expired and reported a bare
        # "arrived 0.048 m off target" -- a distance, with no hint that a joint
        # had been pinned for most of it.
        self._hold_still(self.arrive_settle_s)
        t1 = self._now()
        best_err = float("inf")
        t_improved = self._now()
        while rclpy.ok():
            if contact_abort:
                why = self._contact_abort()
                if why:
                    return False, why
            jaw = K.jaw_position(self.q, self.gripper_len)
            e = target - jaw
            err = float(np.linalg.norm(e))
            if err < self.arrive_tol_m:
                return True, "reached (%.4f m error)" % err
            if err < best_err - self.correct_progress_m:
                best_err = err
                t_improved = self._now()
            elif self._now() - t_improved > self.correct_stall_s:
                q_now = np.asarray(self.q, float)[:4]
                pinned = [self.joint_names[i] for i in range(4)
                          if q_now[i] - V.LIMITS[i, 0] < 1e-3
                          or V.LIMITS[i, 1] - q_now[i] < 1e-3]
                return False, ("stalled %.3f m off target (tol %.3f)%s"
                               % (err, self.arrive_tol_m,
                                  " with %s at a joint limit" % ", ".join(pinned)
                                  if pinned else ""))
            if self._now() - t1 > self.correct_timeout_s:
                return False, "arrived %.3f m off target (tol %.3f)" % (
                    err, self.arrive_tol_m)
            v = (min(speed, slow_speed)
                 if slow_speed is not None and err <= slow_zone else speed)
            step = min(v / self.rate_hz, err)
            dq = self._jaw_step(self.q, e / err * step * self.correct_gain)
            q_new, ok, why = V.safe_step(self.q, dq, 0.02)
            if not ok:
                return False, why
            if contact_abort and self._guard_trip is not None:
                return False, self._contact_abort()
            self._send_q(q_new)
            self._record_executed()
            self._tick(self.rate_hz)
        return False, "shutdown"

    # ---------------------------------------------------------------- harvest
    def _reachable_fruit(self):
        """Fruit inside the arm's envelope, nearest first.

        The shell, not a radius: too close and the arm cannot fold enough to
        reach, too far and it cannot stretch. Fruit already dropped in the
        crate fall out of it on the z test, so they are not picked twice.

        FRUIT THAT HAVE ALREADY USED UP THEIR ATTEMPT ARE EXCLUDED. A failed
        cycle leaves the fruit exactly where it was, so without this the next
        pass re-selects the SAME fruit, fails it the same way, and the
        campaign's `failed >= 2` guard then ends the whole run -- two attempts
        at one awkward fruit, and every other reachable fruit on the plant left
        unpicked. Skipping is what makes the per-fruit timeout a per-FRUIT
        timeout rather than a run timeout. See `_skipped`.
        """
        out = []
        for name, pos in self._fruit_poses().items():
            if name in self._skipped:
                continue
            p = pos - self.base_off
            r = float(np.hypot(p[0], p[1]))
            if self.reach_min <= r <= self.reach_max and abs(p[2]) <= self.reach_z_abs:
                out.append((r, name))
        return [n for _, n in sorted(out)]

    def _startup(self):
        """Acquire ownership only after measured home arrival and settling.

        Fruit ground truth is deliberately not a startup prerequisite: an
        empty camera view must reach bounded DETECT/GLOBAL_SEARCH too.
        """
        if not self._active_startup():
            return False
        if not self._started:
            self._started = True
            # home_pose has arrived and stood down: the sequencer owns the arm.
            self.pub_arm_select.publish(String(data="sequencer"))
            if self.start_delay_s > 0.0:
                self._set_stage("waiting", "%.0fs (sim) for controllers, home "
                                "pose and the fruit field" % self.start_delay_s)
                self._sleep(self.start_delay_s)
                if not rclpy.ok():
                    return False
        return True

    def _on_plate_pose(self, msg):
        """Callback for mobile base plate pose."""
        self._plate_pose = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            self._yaw_from_quat(msg.pose.orientation)
        ])

    def _yaw_from_quat(self, q):
        """Extract yaw from quaternion (Z-axis rotation)."""
        return 2 * np.arctan2(q.z, q.w)

    def _send_plate_velocity(self, vel_x, vel_y, vel_yaw):
        """Send velocity command to plate controller."""
        msg = Float64MultiArray()
        msg.data = [float(vel_x), float(vel_y), float(vel_yaw)]
        self.plate_cmd_pub.publish(msg)

    def _move_plate_to(self, target_xyz, timeout=None):
        """Move mobile base plate to target pose using P control.
        
        target_xyz: [x, y, yaw] in world frame
        Returns True if reached within tolerance.
        """
        if self._plate_pose is None:
            self.get_logger().warn("Cannot move plate: no pose available yet")
            return False
        
        # SIM time (wall clock reads the machine, not the plant), and the
        # executor already spins this node on another thread, so the loop
        # sleeps instead of calling spin_once.
        timeout = self.plate_move_timeout_s if timeout is None else timeout
        start_time = self._now()
        
        while rclpy.ok() and self._now() - start_time < timeout:
            current = self._plate_pose
            if current is None:
                self._sleep(0.05)
                continue
            
            error = target_xyz - current
            error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
            
            dist = np.linalg.norm(error[:2])
            yaw_error = abs(error[2])
            
            if dist < 0.02 and yaw_error < 0.02:
                self._send_plate_velocity(0, 0, 0)
                return True
            
            # P control with saturation
            kp = 1.0
            vel = kp * error
            vel = np.clip(vel, -1.0, 1.0)
            self._send_plate_velocity(vel[0], vel[1], vel[2])
            
            self._sleep(0.05)
        
        self._send_plate_velocity(0, 0, 0)
        self.get_logger().warn("plate move timed out after %.1f s > %.1f s"
                               % (self._now() - start_time, timeout))
        return False

    def _compute_base_reposition(self, fruit_xyz_base):
        """Compute plate position to bring fruit into reach shell.
        
        fruit_xyz_base: fruit position in base_link frame (from detector/oracle)
        
        Returns: [plate_x, plate_y, plate_yaw] in world frame,
                 or None if cannot compute.
        
        The reach shell is: 0.24 <= hypot(x,y) <= 0.32, |z| <= 0.25
        We want to move the plate so that fruit ends up in this shell.
        
        Current: fruit_base = fruit_world - base_world
        After moving plate by delta: new_base_world = base_world + R * delta_xy
        (assuming small yaw change for simplicity)
        
        We want new_fruit_base to be in reach shell.
        new_fruit_base = fruit_world - new_base_world
        = fruit_world - (base_world + delta)
        = fruit_base - delta (approximately, ignoring rotation)
        
        So delta = fruit_base - desired_fruit_base
        
        We choose desired_fruit_base as the closest point in the reach shell
        to the current fruit_base.
        """
        x, y, z = fruit_xyz_base
        r_xy = np.hypot(x, y)
        
        # Desired position in base_link frame: clamp to reach shell
        # Radial clamp
        if r_xy < self.reach_min:
            scale = self.reach_min / max(r_xy, 1e-6)
            x_des, y_des = x * scale, y * scale
        elif r_xy > self.reach_max:
            scale = self.reach_max / max(r_xy, 1e-6)
            x_des, y_des = x * scale, y * scale
        else:
            x_des, y_des = x, y
        
        # Z clamp
        z_des = np.clip(z, -self.reach_z_abs, self.reach_z_abs)
        
        desired_base = np.array([x_des, y_des, z_des])
        delta = np.array([x, y, z]) - desired_base  # how much to move base
        
        # delta is the change needed in base_link frame
        # Plate moves in world frame. base_world = plate_world (approximately)
        # So we need to move plate by delta in world frame
        # But delta is in base_link frame, which is rotated by base_yaw relative to world
        
        base_yaw = self.q[0] if len(self.q) > 0 else 0.0
        c, s = np.cos(base_yaw), np.sin(base_yaw)
        R = np.array([[c, -s], [s, c]])
        delta_world = R @ delta[:2]
        
        current_plate = self._plate_pose if self._plate_pose is not None else np.zeros(3)
        target_plate = current_plate.copy()
        target_plate[0] += delta_world[0]
        target_plate[1] += delta_world[1]
        # Keep yaw unchanged for now (could optimize for better approach)
        
        return target_plate

    def _reposition_base_for_target(self, target_xyz_base):
        """Move mobile base to bring target into reach shell, then re-detect."""
        if not self.base_reposition:
            return False
        
        if self._plate_pose is None:
            self.get_logger().warn("Base reposition requested but no plate pose available")
            return False
        
        self.get_logger().info("Plan C: Repositioning base for target at %s" % 
                               np.round(target_xyz_base, 3))
        
        target_plate = self._compute_base_reposition(target_xyz_base)
        if target_plate is None:
            return False
        
        self.get_logger().info("  Moving plate from %s to %s" % 
                               (np.round(self._plate_pose, 3), np.round(target_plate, 3)))
        
        ok = self._move_plate_to(target_plate)
        if not ok:
            self.get_logger().error("  Failed to move plate to target")
            return False
        
        # Wait for perception to update with new camera pose
        self.get_logger().info("  Waiting for perception update...")
        self._sleep(2.0)
        
        # Force a fresh perception update
        self._update_perception()
        self.ap.tick(self._now())
        
        return True

    def run(self):
        """One pick, or a whole campaign."""
        if not self._startup():
            return
        if not self.harvest_all:
            if self.fast_mode:
                self._cycle_fsm()  # Use new FSM (Phase 8)
            else:
                self._cycle()
            return

        picked, failed, t0 = 0, 0, self._now()
        while rclpy.ok() and picked + failed < self.max_picks:
            if self.fast_mode:
                ok = self._cycle_fsm()  # Use new FSM (Phase 8)
            else:
                ok = self._cycle()
            if ok:
                picked += 1
            else:
                failed += 1
                # Perception bounds termination; simulator truth is scoring
                # only. Continuing after an unknown manipulation failure could
                # scan while still holding a fruit, so stop the campaign.
                break
        mins = (self._now() - t0) / 60.0
        msg = ("HARVEST | %d picked, %d failed, %.1f min (sim) | %s"
               % (picked, failed, mins,
                  "%d still reachable" % len(self._reachable_fruit())
                  if self.poses is not None
                  else "reachable count not known at runtime (no ground truth)"))
        self.get_logger().info("sequencer: %s" % msg)
        self.pub_result.publish(String(data=msg))
        self._set_stage("harvest_done", msg)
        if self.shutdown_when_done:
            self._sleep(1.0)
            rclpy.shutdown()

    def _run_guarded(self):
        """A worker exception must never leave a velocity command latched."""
        import traceback
        try:
            self.run()
        except Exception as exc:
            self.get_logger().error("sequencer worker failed: %s\n%s" % (exc, traceback.format_exc()))
            if rclpy.ok():
                self._enable(False)
                self._zero_arm()
                self.ap.go("recovery", "worker exception: " + str(exc))
                self.pub_result.publish(String(data="FAIL | worker exception: " + str(exc)))
        finally:
            if rclpy.ok() and self._started:
                self._enable(False)
                self._zero_arm()

    # ------------------------------------------------------------------- main
    def _cycle(self):
        if not rclpy.ok():
            return False

        before = self._fruit_poses()
        if len(before) <= 6:
            self.get_logger().info(
                "sequencer[%s]: fruit at start: %s"
                % (self.method,
                   {k: np.round(v, 3).tolist() for k, v in before.items()}))
        else:
            self.get_logger().info(
                "sequencer[%s]: %d fruit in the scene, %d reachable"
                % (self.method, len(before), len(self._reachable_fruit())))

        # 1. Detect/search, hold one GateBank ID through servo and reacquire,
        # then require fresh multi-frame confirmation at the pre-grasp pose.
        t0 = self._now()
        ok, why = self._perceive_and_approach()
        if not ok:
            return self._finish("FAIL", why, before)
        servo_s = self._now() - t0

        # 2. open-loop advance along the approach axis onto the fruit
        self._set_stage("advance")
        jaw0 = K.jaw_position(self.q, self.gripper_len)
        approach = K.tool_axis(self.q)
        # How far to go is not guessed: it is the gap the servo just converged
        # to, read from the same parameter the servo law placed its goal with,
        # so the two cannot drift apart.
        advance = max(0.0, self._servo_param("pregrasp_jaw_dist_m", 0.065))
        # ...plus a correction for where the servo ACTUALLY converges. MEASURED
        # under Classic, the fruit ended up +0.012..0.016 m PAST the jaw centre
        # along the approach with lateral error only 0.003 m -- a range bias in
        # the radius-derived Z, not an aiming error.
        #
        # DEFAULT 0, AND IT MUST STAY 0 UNTIL THE OFFSET'S CAUSE IS FIXED.
        # Advancing further to "close the gap" was tried and is actively
        # harmful; the note is kept because the same idea will otherwise be
        # retried. NOTE the Classic measurement was taken against a fruit with
        # gravity disabled and nothing holding it, which is no longer the
        # scene: the fruit is now on a real pedicel. The bias must be
        # re-measured on Fortress before it is compensated anywhere.
        advance += float(self.get_parameter("advance_extra_m").value)
        target = jaw0 + advance * approach
        ok, why = self._move_jaw_to(target, self.advance_speed,
                                    follow_line=True)
        if not ok:
            return self._finish("FAIL", "advance failed: %s" % why, before)

        # WHERE DID THE JAW ACTUALLY LAND? Ground truth from the simulator,
        # logged but never fed back -- it is the only way to tell a lateral
        # miss from a short/long one when the verdict is just "closed on
        # nothing". _fruit_poses is WORLD; jaw_position is BASE.
        jaw_now = K.jaw_position(self.q, self.gripper_len)
        approach_now = K.tool_axis(self.q)
        nearest = None
        for name, pos in sorted(self._fruit_poses().items()):
            dvec = (pos - self.base_off) - jaw_now
            d = float(np.linalg.norm(dvec))
            along = float(np.dot(dvec, approach_now))
            lateral = float(np.linalg.norm(dvec - along * approach_now))
            if d < 0.20:
                self.get_logger().info(
                    "  grasp check: %s at jaw-frame offset %s |d|=%.4f "
                    "along-approach=%+.4f lateral=%.4f"
                    % (name, np.round(dvec, 4), d, along, lateral))
            if nearest is None or d < nearest[1]:
                nearest = (name, d, along, lateral)

        # 3. close
        #
        # THE OFFSET IS NOW FED BACK, not just logged. It used to be printed
        # and dropped -- the comment above said so. It is the ONLY quantity
        # that separates a grasp from a KNOCK: the jaws span
        # GRIPPER_MAX_OPEN (0.060 m when the run below was measured, 0.081 m
        # since 2026-09-08, D-43), so a fruit whose centre is more than about
        # half that off the tool axis cannot be enclosed no matter what the
        # force sensors read. MEASURED on a real run: lateral 0.0398 m with a
        # 0.0113 m fruit radius, i.e. the near edge 1.5 mm outside the open
        # finger -- the close then swept the finger THROUGH it and shoved it
        # sideways. Two fruit detached and fell 0.92 m and 1.02 m.
        #
        # It rides in the stage DETAIL because that is already latched,
        # published and recorded; adding a topic for it would be a second
        # channel carrying one number. pipeline_recorder parses it into the
        # grasp_contact row, where it is the label a knock-vs-grasp
        # classifier trains against.
        detail = ""
        if nearest is not None:
            detail = ("nearest=%s d=%.4f along=%+.4f lateral=%.4f"
                      % (nearest[0], nearest[1], nearest[2], nearest[3]))
        self._set_stage("close", detail)
        self._send_grip(self.grip_closed)
        self._sleep(self.grip_settle_s)

        # 4. retreat back along the same axis.
        # UNDER FORTRESS THIS LEG IS THE PULL THAT DETACHES THE FRUIT. Under
        # Classic nothing held the fruit and the retreat only revealed whether
        # the jaws had trapped it; here the pedicel is a real joint and the
        # retreat has to generate the ripeness-dependent detachment tension
        # before abscission_node will sever it. A retreat that is too short or
        # too gentle now fails as "the fruit stayed on the plant", which is a
        # physical result and not a bookkeeping one.
        self._set_stage("retreat")
        jaw1 = K.jaw_position(self.q, self.gripper_len)
        ok, why = self._move_jaw_to(jaw1 - self.retreat_m * approach,
                                    self.advance_speed)
        if not ok:
            return self._finish("FAIL", "detach retreat failed: " + why, before)
        self._sleep(1.0)

        after = self._fruit_poses()
        moved = {k: float(np.linalg.norm(after[k] - before[k]))
                 for k in before if k in after}

        # A GRASP IS "THE FRUIT CAME WITH THE GRIPPER", NOT "THE FRUIT MOVED".
        #
        # This used to be `max(displacement) > success_move_m`, and that scores
        # the WRONG WAY ROUND: the fruit that moved furthest is the one most
        # likely to have been knocked off, and displacement alone cannot tell
        # carrying from dropping. MEASURED, and it is not a corner case:
        #   * baseline run - "grasped fruit_00", displacement 11.31 m, both
        #     tactile pads reading 0.0 N with the sensor live at 50 Hz;
        #   * two later runs - FAIL "ended 4.279 m / 5.492 m from the drop
        #     point", the fruit having rolled there on its own.
        #
        # It is worse than a stale threshold, because a dropped fruit in this
        # simulator NEVER STOPS. ISOLATED 2026-09-04 in a three-body world
        # (.phys/roll_test.world): a sphere and a box of identical mass, size
        # and friction were given the same steady push; the box did not move
        # (5e-06 m, static friction holding correctly) while the sphere
        # accelerated without bound (6962 m -> 29452 m). Fruit are spheres,
        # DART models no rolling resistance, and `<velocity_decay>` is inert
        # here - the same sphere with angular decay 2.0 matched the undamped
        # one to seven significant figures. So a fruit that falls rolls for the
        # rest of the episode, and its displacement grows without limit.
        #
        # The fix is a criterion physics cannot inflate: the fruit must have
        # moved AND must still be at the jaw. `grasp_radius_m` is generous on
        # purpose - it asks "did this come with me", not "is it perfectly
        # centred", which is what offset_d in grasp_contact already reports.
        jaw_w = K.jaw_position(self.q, self.gripper_len) + self.base_off
        held = {k: float(np.linalg.norm(after[k] - jaw_w)) for k in moved}
        cand = [k for k in moved
                if moved[k] > self.success_move_m and held[k] <= self.grasp_radius_m]
        best = min(cand, key=held.get) if cand else None
        grasped = best is not None
        if not grasped and moved:
            # Never a bare verdict: name the fruit that moved most, say how far
            # it ended up from the jaw, and print both thresholds.
            far = max(moved, key=moved.get)
            self.get_logger().info(
                "  grasp test: no fruit both moved > %.3f m AND stayed within "
                "%.3f m of the jaw. Furthest-moved was %s at %.3f m displaced "
                "but %.3f m from the jaw%s."
                % (self.success_move_m, self.grasp_radius_m, far, moved[far],
                   held[far],
                   " - it left on its own, it was not carried"
                   if held[far] > self.grasp_radius_m else ""))
        if not grasped:
            # SAY WHICH HALF OF THE TEST FAILED. This message used to read
            # "no fruit moved more than 0.020 m" under a displacement-only
            # criterion; with the two-part test above that wording is wrong and
            # actively misleading, because a fruit CAN have moved 7.8 m and
            # still fail. MEASURED: exactly that, on the run that verified this
            # change. The two cases have opposite meanings for the operator -
            # nothing was touched, versus something was knocked off - and the
            # log must not conflate them.
            far = max(moved, key=moved.get) if moved else None
            if far is not None and moved[far] > self.success_move_m:
                why = ("fruit moved but none was carried: %s displaced %.4f m "
                       "and ended %.4f m from the jaw (limit %.3f m). It was "
                       "knocked off, not picked"
                       % (far, moved[far],
                          float(np.linalg.norm(after[far] - jaw_w)),
                          self.grasp_radius_m))
            else:
                why = ("no fruit moved more than %.3f m (best %s) - jaws "
                       "closed on nothing, or the pull never reached the "
                       "pedicel's detachment threshold"
                       % (self.success_move_m,
                          ("%s %.4f m" % (far, moved[far])) if far else "n/a"))
            return self._finish("FAIL", why, before, moved)

        if not self.place_enabled:
            return self._finish("SUCCESS",
                                "%s moved %.3f m with the gripper (servo %.1fs)"
                                % (best, moved[best], servo_s), before, moved)

        # ------------------------------------------------------ 5. PICK & PLACE
        # Everything above this point is the grasp the package always measured.
        # From here the fruit is IN THE JAWS and has to be carried somewhere,
        # which is a different motion problem: long, unconstrained by the
        # camera, and much better served by the joint-space planner than by the
        # resolved-rate integrator that flies the approach.
        # WELD IT NOW, not at close. The grasp itself has already been tested
        # by this point -- the jaws closed, the retreat generated the pedicel's
        # ripeness-dependent detachment tension, and abscission severed it. So
        # D-40's selectivity result (a gripper capped at the non-bruising 6.0 N
        # lets a green fruit slip before it abscises) is measured on the way in
        # and is untouched. The weld only guarantees the TRANSFER, which
        # friction at 8.16 N of hold does not survive under acceleration.
        self._weld(best, True)

        self.pub_target.publish(self._point(after[best] - self.base_off))

        # 5a. lift clear of the truss before swinging -- a fruit dragged
        #     sideways at truss height takes the neighbouring fruit with it.
        self._set_stage("lift")
        jaw2 = K.jaw_position(self.q, self.gripper_len)
        ok, why = self._move_jaw_to(jaw2 + np.array([0.0, 0.0, self.lift_m]),
                                    self.advance_speed)
        if not ok:
            return self._finish("FAIL", "lift failed: %s" % why, before, moved)

        # 5b. plan the carry. ik_best_pitch rather than a fixed pitch: the
        #     release point is off to one side, and letting the planner choose
        #     the tool pitch is what keeps it inside the joint envelope.
        self._set_stage("plan_place",
                        "target %s" % np.round(self.place_xyz, 3).tolist())
        q_place, info = K.ik_best_pitch(tuple(self.place_xyz), self.gripper_len)
        if q_place is None:
            return self._finish("FAIL", "place pose unreachable: %s"
                                % info.get("reason", "?"), before, moved)

        if self.carry_mode == "pbvs":
            # PBVS CARRY. pbvs_node's task is 3D jaw position plus tool pitch,
            # driven by a damped-pseudo-inverse resolved-rate law and closed on
            # the measured state. _move_jaw_to is that same law. The only
            # difference is where the goal comes from -- the crate's known
            # position rather than a stereo detection -- because there is no
            # fruit to see once it is in the jaws. So this is PBVS's control,
            # not its perception.
            self._set_stage("carry", "pbvs to %s"
                            % np.round(self.place_xyz, 3).tolist())
            path = Path()
            path.header.frame_id = "base_link"
            path.header.stamp = self.get_clock().now().to_msg()
            path.poses = [self._jaw_pose(self.q), self._jaw_pose(q_place)]
            self.pub_planned.publish(path)
            ok, why = self._move_jaw_to(self.place_xyz, self.advance_speed)
            if not ok:
                return self._finish("FAIL", "pbvs carry failed: %s" % why,
                                    before, moved)
        else:
            # FULL SPEED, and slowing it down was TRIED AND REVERTED under
            # Classic. The theory was that inertial load on a friction grasp
            # goes as the square of traverse speed, so halving vmax should
            # help. MEASURED over four runs at vmax 0.30 the place failed 4/4,
            # against 2/4 SUCCESS at the full 0.6 -- the fruit was not being
            # shaken loose in transit at all, it was already gone by the time
            # the carry started. Recorded so the same idea is not retried.
            # THAT MEASUREMENT PREDATES THE PORT (different engine, and the
            # fruit now has weight); it bounds what to expect, it does not
            # describe this stack.
            traj, total_s, why = self._plan_to(q_place, "carry")
            if traj is None:
                return self._finish("FAIL", why, before, moved)
            self._publish_plan(traj)
            self.get_logger().info(
                "planned carry: %d points, %.2f s, tool pitch %.1f deg"
                % (len(traj), total_s, info.get("pitch_deg", float("nan"))))
            self._set_stage("carry", "plan, %d pts / %.1fs" % (len(traj), total_s))
            ok, why = self._execute(traj)
            if not ok:
                return self._finish("FAIL", "carry failed: %s" % why, before,
                                    moved)
        self._sleep(1.0)

        # 5c. release. NO GRAVITY CALL HERE, and its absence is the point:
        #     the fruit has had real weight and a real pedicel since it was
        #     spawned, so opening the jaws is the whole release. Under Classic
        #     this block had to switch gravity back on through
        #     /gazebo/set_link_properties or the fruit hung in mid-air.
        self._set_stage("release")
        # RELEASE IS EXPLICIT AND COMES FIRST. The weld outlives contact by
        # design, so opening the jaws does not drop the fruit -- the joint has
        # to be severed, and it is severed here rather than inferred from the
        # gripper command. Order matters: release then open, or the jaws open
        # against a still-welded fruit.
        was_welded = self._welded is not None
        released = self._weld(best, False)
        if was_welded and not released:
            return self._finish("FAIL", "carry weld release not confirmed", before, moved)
        self._send_grip(self.grip_open)
        self._sleep(2.0)

        # 5d. Verify placement, then return through checked bounded segments
        # to the measured initial observation pose before unlocking the ID.
        self.pub_executed.publish(self.executed)
        placed = self._fruit_poses()
        drop = self.place_xyz + self.base_off
        err = (float(np.linalg.norm((placed[best] - drop)[:2]))
               if best in placed else float("nan"))
        # D-81: without ground truth (detector mode: _fruit_poses is empty)
        # the GT test can never pass, so a placed fruit was never marked
        # completed and its target point never excluded; the detector's
        # remembered track at the now-empty site was picked again (MEASURED
        # GUI run 4, pick 3 -> fruit_02's old point). With no GT, the sensor-
        # verified, released carry counts as completed.
        no_gt = not placed
        if (err == err and err < self.place_tol_m) or no_gt:
            if self._last_target_xyz is not None:
                self._completed_xyz.append(self._last_target_xyz.copy())
            self.ap.released()
            if not self._return_observation():
                return self._finish("FAIL", "placed, but safe return failed: " + self.ap.failure,
                                    before, moved)
            self.ap.detect(self._now())
            return self._finish(
                "SUCCESS",
                "picked %s and placed it %.3f m from the drop point "
                "(servo %.1fs, carried %.3f m)"
                % (best, err, servo_s,
                   float(np.linalg.norm(placed[best] - before[best]))
                   if best in placed and best in before else float("nan")),
                before, {k: float(np.linalg.norm(placed[k] - before[k]))
                         for k in before if k in placed})
        return self._finish(
            "FAIL",
            "grasped %s but it ended %.3f m from the drop point (tol %.3f)"
            % (best, err, self.place_tol_m), before,
            {k: float(np.linalg.norm(placed[k] - before[k]))
             for k in before if k in placed})

    def _finish(self, verdict, why, before, moved=None):
        self._enable(False)
        self._zero_arm()
        if verdict != "SUCCESS":
            self.ap.go("recovery", why)
        # NEVER END AN EPISODE STILL HOLDING. If a leg after the weld failed --
        # lift, carry, plan -- the fruit is welded to a jaw that is about to go
        # home, and it would ride there and be counted as placed by the next
        # run. Release is idempotent, so this is safe on every path including
        # the ones that never welded.
        if self._welded:
            self._weld(self._welded, False)
        msg = "%s | %s | %s" % (self.method.upper(), verdict, why)
        if moved:
            msg += " | displacements: " + ", ".join(
                "%s=%.4f" % (k, v) for k, v in sorted(moved.items()))
        self.get_logger().info("sequencer: %s" % msg)
        self.pub_result.publish(String(data=msg))
        if not self.harvest_all and verdict == "SUCCESS":
            self.ap.go("done", "single-pick run completed")
        if self.shutdown_when_done and not self.harvest_all:
            # Let the latched result actually leave the socket before the node
            # dies -- publishing and shutting down in the same breath drops it.
            self._sleep(1.0)
            rclpy.shutdown()
        return verdict == "SUCCESS"

    # ================================================================
    # FAST PICK & PLACE STATE MACHINE (Phase 5)
    # ================================================================
    def _enter_state(self, new_state):
        """Transition to a new state with timing."""
        now = self._now()
        if self._state_start_time > 0:
            # Accumulate time in previous state
            prev = self.state
            self._state_times[prev] = self._state_times.get(prev, 0.0) + (now - self._state_start_time)
        self.state = new_state
        self._state_start_time = now
        self._set_stage(new_state.value)
        self.get_logger().info("STATE -> %s" % new_state.value)

    def _log_state_timing(self):
        """Log timing breakdown for the completed cycle."""
        total = sum(self._state_times.values())
        if total > 0:
            parts = ["%s=%.2fs" % (s.value, t) for s, t in self._state_times.items()]
            self.get_logger().info("CYCLE TIMING: total=%.2fs | %s" % (total, " | ".join(parts)))
            # Publish detailed timing
            import json
            self.pub_timing.publish(String(data=json.dumps({
                "cycle_total": total,
                "states": {s.value: t for s, t in self._state_times.items()}
            })))

    # ================================================================
    # PICK-AND-PLACE FSM METHODS (Phase 8)
    # ================================================================
    def _publish_fsm_state(self):
        """Publish current FSM state for RViz visualization."""
        import json
        # Candidate records also carry NumPy IK results for execution.  Do not
        # publish those internal arrays directly: String telemetry must remain
        # JSON-serializable, and RViz only needs the ranked target metadata.
        queue = [{
            "id": c.get("id"),
            "score": float(c["score"]),
            "dist": float(c["dist"]),
            "manipulability": float(c["manipulability"]),
            "xyz": [float(v) for v in c["xyz"]],
        } for c in self._pick_queue]
        self.pub_fsm_state.publish(String(data=json.dumps({
            "state": self.state.value,
            "target": self._current_target,
            "target_xyz": [float(v) for v in self._current_target_xyz] if self._current_target_xyz is not None else None,
            "search_sweep": self._search_sweep_count,
            "pick_queue": queue,
            "pick_queue_idx": self._pick_queue_idx,
            "picks_attempted": self._picks_attempted,
            "picks_succeeded": self._picks_succeeded,
            "picks_placed": self._picks_placed,
            "contact_aborts": self._contact_aborts,
            "lost_target_aborts": self._lost_target_aborts,
            "skipped_contact": self._skipped_contact,
            "lost_target": self._lost_target,
            "retention": getattr(self, "_retention", []),
            "skipped_sliver": self._skipped_sliver,
            "skipped_clearance": self._skipped_clearance,
            "bucket_pose": [float(v) for v in self._bucket_pose] if self._bucket_pose is not None else None,
        })))

    def _publish_search_sweep(self):
        """Publish search sweep info for RViz."""
        import json
        self.pub_search_sweep.publish(String(data=json.dumps({
            "sweep_count": self._search_sweep_count,
            "max_sweeps": self.max_search_sweeps,
            "step_deg": self.search_step_deg,
            "direction": self._search_sweep_direction,
        })))

    def _compute_jacobian_condition(self, q):
        """Compute manipulator Jacobian condition number."""
        J = K.jacob_jaw(q[:4], self.gripper_len)
        try:
            cond = np.linalg.cond(J)
            return cond
        except np.linalg.LinAlgError:
            return float('inf')

    def _desingularize(self):
        """Drive arm out of singularity using null-space recovery controller."""
        if self.q is None:
            return False, "no joint state"
        
        # Check current condition number
        cond = self._compute_jacobian_condition(self.q)
        self.get_logger().info("Initial Jacobian condition number: %.2f" % cond)
        
        if cond < 100:  # Already non-singular
            return True, "already non-singular"
        
        # Use singularity recovery parameters (from servo node, mirrored here)
        recovery_gain = getattr(self, 'singularity_recovery_gain', 0.5)
        max_step = getattr(self, 'singularity_recovery_max_step', 0.02)
        
        # Try to move to home pose (non-singular configuration)
        q_goal = np.array(self.home_q[:4])
        q_now = np.asarray(self.q[:4])
        
        # Plan trajectory to home
        traj, _, why = K.plan([q_now, q_goal], vmax=self.plan_vmax, rate_hz=self.plan_rate_hz)
        if traj is None:
            return False, "planning to home failed: %s" % why
        
        # Execute with singularity monitoring
        for qq in traj:
            if not rclpy.ok():
                return False, "shutdown"
            cond = self._compute_jacobian_condition(qq)
            if cond < 50:
                self.get_logger().info("Desingularized at condition %.2f" % cond)
                break
            q_new, ok, why = V.safe_step(qq, qq - qq, max_step)  # just check step
            if not ok:
                return False, why
            self._send_q(np.asarray(list(qq) + [self.q[4]]))
            self._record_executed()
            self._tick(self.plan_rate_hz)
        
        # Final check
        cond = self._compute_jacobian_condition(self.q)
        self._singularity_recovery_triggers += 1
        if cond < 100:
            return True, "desingularized (cond=%.1f)" % cond
        return False, "still singular (cond=%.1f)" % cond

    def _verify_nonsingular(self):
        """Verify non-singularity via Jacobian condition number."""
        if self.q is None:
            return False, "no joint state"
        cond = self._compute_jacobian_condition(self.q)
        self.get_logger().info("Verifying non-singularity: condition=%.2f" % cond)
        if cond < 100:
            return True, "non-singular (cond=%.1f)" % cond
        return False, "singular (cond=%.1f)" % cond

    def _blob_search(self):
        """Run perception node looking for fruit blobs with timeout."""
        # The detector is already running; we just need to wait for detections
        # with a short timeout, then sweep if none found
        start = self._now()
        while rclpy.ok() and self._now() - start < self.blob_search_timeout_s:
            self._update_perception()
            self.ap.tick(self._now())
            
            # Check if we have any valid detections
            if self.ap.latest and self.ap.latest.targets:
                # Filter for valid 3D detections
                valid_targets = {}
                for tid, target in self.ap.latest.targets.items():
                    d = target["detection"]
                    xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                                    self._get_detection_attr(d, 'table_y_m'),
                                    self._get_detection_attr(d, 'table_z_m')])
                    if self._get_detection_attr(d, 'table_frame_valid', False) and np.all(np.isfinite(xyz)):
                        valid_targets[tid] = target
                if valid_targets:
                    return True, "found %d blobs" % len(valid_targets)
            self._sleep(0.05)
        return False, "no blobs found in %.1fs" % self.blob_search_timeout_s

    def _search_sweep_step(self):
        """Perform one incremental joint/end-effector angular sweep."""
        if self.q is None:
            return False, "no joint state"
        
        # Sweep base_y joint (shoulder pan) by search_step_deg
        step_rad = np.deg2rad(self.search_step_deg) * self._search_sweep_direction
        q_now = np.asarray(self.q[:4]).copy()
        
        # Alternate between base_y and base_z for broader coverage
        if self._search_sweep_count % 2 == 0:
            # Sweep base_y (joint 1)
            q_now[1] += step_rad
        else:
            # Sweep base_z (joint 0) 
            q_now[0] += step_rad
        
        # Check joint limits
        q_now = np.clip(q_now, V.LIMITS[:4, 0], V.LIMITS[:4, 1])
        
        # Move to new pose
        ok, why = self._move_jaw_to(K.jaw_position(np.array(list(q_now) + [self.q[4]]), self.gripper_len),
                                     self.advance_speed)
        if not ok:
            return False, "sweep move failed: %s" % why
        
        self._search_sweep_count += 1
        self._publish_search_sweep()
        self.get_logger().info("Search sweep %d/%d (step=%.1f deg)" % 
                               (self._search_sweep_count, self.max_search_sweeps, self.search_step_deg))
        
        # Reverse direction at ends
        if self._search_sweep_count % 4 == 0:
            self._search_sweep_direction *= -1
        
        return True, "sweep step completed"

    def _candidate_ranking(self):
        """Rank detected blobs by reachability score."""
        if not self.ap.latest or not self.ap.latest.targets:
            return False, "no targets to rank"

        candidates = []
        jaw_pos = K.jaw_position(self.q, self.gripper_len)
        invalid = 0
        ik_rejected = 0
        skipped_contact = 0

        for tid, target in self.ap.latest.targets.items():
            d = target["detection"]
            xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                            self._get_detection_attr(d, 'table_y_m'),
                            self._get_detection_attr(d, 'table_z_m')])
            
            if not self._get_detection_attr(d, 'table_frame_valid', False) or not np.all(np.isfinite(xyz)):
                invalid += 1
                continue
            
            # The detector's table_x/y/z_m contract is already base_link.  The
            # detector obtains this point by applying the camera->base TF, so
            # subtracting base_off here would apply the world->base transform a
            # second time (and, in bio scenes, move the target roughly 1.2 m
            # below the arm).  Ground-truth fruit poses are world-frame and do
            # need base_off subtraction; visual detections do not.
            xyz_base = xyz

            # D-81: never rank a completed target again -- not by id (the
            # detector's track can follow the placed fruit into the bucket),
            # not near a completed site, and not near the drop point, where a
            # fruit is already harvested (MEASURED GUI runs 6 and 8: pick 2
            # chose target 0, the fruit just placed, and lost it).
            if tid in self.ap.completed:
                skipped_contact += 1
                continue
            excl = float(self.search_config.completed_target_exclusion_m)
            if any(np.linalg.norm(xyz_base - np.asarray(c)) < excl for c in self._completed_xyz):
                skipped_contact += 1
                continue
            if float(np.linalg.norm(xyz_base[:2] - np.asarray(self.place_xyz, float)[:2])) \
                    <= self.harvested_zone_m:
                skipped_contact += 1
                continue

            # a sliver of a hidden fruit (part B) is looked at again from the
            # standoff before it is grasped or skipped; see _sliver_check
            sliver = self._sliver(tid, d)
            if any(np.linalg.norm(xyz_base - np.asarray(sl["xyz"]))
                   <= self.lost_target_skip_radius_m for sl in self._skipped_sliver):
                skipped_contact += 1
                continue

            if any(np.linalg.norm(xyz_base - np.asarray(sk["xyz"]))
                   <= self.contact_skip_radius_m for sk in self._skipped_contact):
                skipped_contact += 1
                continue
            if any(np.linalg.norm(xyz_base - np.asarray(lt["xyz"]))
                   <= self.lost_target_skip_radius_m for lt in self._lost_target):
                skipped_contact += 1
                continue
            if any(np.linalg.norm(xyz_base - np.asarray(sc["xyz"]))
                   <= self.lost_target_skip_radius_m for sc in self._skipped_clearance):
                skipped_contact += 1
                continue

            # Check IK feasibility
            q_ik, info = K.ik_best_pitch(tuple(xyz_base), self.gripper_len)
            if q_ik is None:
                ik_rejected += 1
                continue  # Not reachable
            
            # Distance from jaw
            dist = float(np.linalg.norm(xyz_base - jaw_pos))
            
            # Manipulability margin (inverse of condition number)
            cond = self._compute_jacobian_condition(q_ik)
            manipulability = 1.0 / max(cond, 1.0)
            
            # Reachability score combining: IK feasibility, distance weighted by reach_bias, manipulability
            reach_bias = 0.7  # from launch args
            score = (reach_bias * (1.0 / (1.0 + dist)) + 
                     (1.0 - reach_bias) * manipulability)
            
            candidates.append({
                'id': tid,
                'xyz': xyz_base,
                'score': score,
                'dist': dist,
                'manipulability': manipulability,
                'q_ik': q_ik,
                # the pose this scan saw it from (view_acquisition)
                'seen_q': np.asarray(self.q, float)[:4].copy(),
                'sliver': sliver
            })
        
        if not candidates:
            return False, ("no reachable candidates (%d targets: %d invalid, "
                           "%d failed IK, %d skipped on contact/lost_target/sliver/clearance)" %
                          (len(self.ap.latest.targets), invalid, ik_rejected,
                           skipped_contact))
        
        # Sort by score (descending)
        candidates.sort(key=lambda c: c['score'], reverse=True)
        
        # Cap at max_picks if harvest_all is false
        if not self.harvest_all:
            candidates = candidates[:self.max_picks]
        
        self._pick_queue = candidates
        self._pick_queue_idx = 0
        
        self.get_logger().info("Ranked %d candidates:" % len(candidates))
        for i, c in enumerate(candidates):
            self.get_logger().info("  %d: %s score=%.3f dist=%.3f manip=%.3f" % 
                                   (i, c['id'], c['score'], c['dist'], c['manipulability']))
        
        return True, "ranked %d candidates" % len(candidates)

    def _persist_search(self, why):
        """D-89: nothing to rank with picks left -> back to the observation
        pose (where the scene was first seen from), then re-rank on every
        frame for search_persist_s. (ok, why) as _candidate_ranking."""
        q_obs = getattr(self, "_observation_q", None)
        q_goal = np.asarray(q_obs if q_obs is not None else self.home_q, float)[:4]
        self.get_logger().warn(
            "search_persist: no candidates (%s); returning to the observation pose %s and "
            "looking for %.1f s" % (why, np.round(q_goal, 3).tolist(), self.search_persist_s))
        if float(np.max(np.abs(np.asarray(self.q, float)[:4] - q_goal))) > self.transit_arrive_tol_rad:
            ok_m, why_m = (None, "legacy planner")
            if self.transit_planner == "map":
                ok_m, why_m = self._map_leg(q_goal, "observe", spheres=self._map_spheres())
            if not ok_m:
                traj, _, why_p = K.plan([np.asarray(self.q, float)[:4], q_goal],
                                        vmax=self.transit_vmax, rate_hz=self.plan_rate_hz)
                ok_m, why_m = self._execute_blended(traj) if traj is not None else (False, why_p)
            if not ok_m:
                self.get_logger().warn("search_persist: observation pose not reached: %s" % why_m)
        self.ap.detect(self._now())
        t0 = self._now()
        ok, why2 = False, why
        while rclpy.ok() and self._now() - t0 < self.search_persist_s:
            self._update_perception()
            self.ap.tick(self._now())
            ok, why2 = self._candidate_ranking()
            if ok:
                self.get_logger().info("search_persist: %s after %.1f s at the observation pose"
                                       % (why2, self._now() - t0))
                break
            self._sleep(0.1)
        return ok, why2

    def _query_bucket_pose(self):
        """Re-query bucket position from TF (bucket frame may be moving)."""
        try:
            from tf2_ros import Buffer, TransformListener
            from rclpy.time import Time
            from rclpy.duration import Duration
            
            tf_buf = Buffer()
            tf_lis = TransformListener(tf_buf, self)
            
            # Wait for transform
            tfm = tf_buf.lookup_transform(
                "base_link", "bucket_drop", Time(),
                timeout=Duration(seconds=1.0))
            
            self._bucket_pose = np.array([
                tfm.transform.translation.x,
                tfm.transform.translation.y,
                tfm.transform.translation.z
            ])
            self.get_logger().info("Bucket pose queried: %s" % np.round(self._bucket_pose, 3))
            return True, "bucket pose updated"
        except Exception as e:
            self.get_logger().warn("Failed to query bucket pose: %s" % e)
            # Fallback to static place_xyz
            self._bucket_pose = self.place_xyz.copy()
            return False, "using fallback bucket pose"

    def _target_lost(self, seen):
        """Why the locked target counts as lost, or None while it is tracked.

        `seen` is the caller's [last_seen_sim_s, last_frame_stamp] pair. Only a
        NEW perception frame that still contains the locked id refreshes it, so
        a retired track, an empty detection array and a stalled detector all
        count as unseen.
        """
        latest = self.ap.latest
        if latest is not None and latest.stamp > seen[1]:
            seen[1] = latest.stamp
            if self.ap.locked in latest.targets:
                seen[0] = self._now()
        unseen = self._now() - seen[0]
        if self.target_loss_timeout > 0.0 and unseen > self.target_loss_timeout:
            return ("target %s lost: unseen for %.2f s > target_loss_timeout "
                    "%.2f s" % (self.ap.locked, unseen, self.target_loss_timeout))
        return None

    def _retreat_to_standoff(self, target_xyz, stage="lost_target_retreat"):
        """After a lost target: stop, then back the jaw out to the standoff.

        Backs out along the target->jaw line to pregrasp_jaw_dist_m from the
        last commanded target. A jaw already at or beyond the standoff (the
        usual case for a loss during the coarse leg) only stops.
        """
        self._set_stage(stage)
        self._enable(False)
        self._servo_owned = False
        self._hold_still(self.arrive_settle_s)
        target = np.asarray(target_xyz, float)
        jaw = K.jaw_position(self.q, self.gripper_len)
        away = jaw - target
        d = float(np.linalg.norm(away))
        standoff = self._servo_param("pregrasp_jaw_dist_m", 0.065)
        if d >= standoff - self.arrive_tol_m or d < 1e-9:
            return True, "stopped; already %.4f m from target (standoff %.3f m)" % (d, standoff)
        ok, why = self._move_jaw_to(target + away / d * standoff, self.advance_speed,
                                    follow_line=True)
        return ok, "%s; backed out %.4f m to standoff %.3f m" % (why, standoff - d, standoff)

    def _acquire_view(self, candidate):
        """Bring the locked target into view before its coarse leg
        (view_acquisition). In view already: nothing to do. Otherwise move the
        camera back to the joint pose the scan saw it from (planned and
        guarded like the transit legs), then wait up to
        view_reacquire_timeout_s FROM ARRIVAL for a new frame with the locked
        ID -- the tracker re-associates a fruit it lost by 3D position, size
        and hue. Returns (ok, why)."""
        tid = candidate['id']
        self._update_perception()
        latest = self.ap.latest
        if latest is not None and tid in latest.targets:
            return True, "target %s in view" % tid
        q_view = candidate.get('seen_q')
        if q_view is None:
            return False, "target %s not in view and no viewpoint recorded" % tid
        self._set_stage("view_acquisition", "target %s not in view; back to its scan "
                        "viewpoint" % tid)
        q_now = np.asarray(self.q, float)[:4]
        q_start = np.clip(q_now, K.JOINT_BOUNDS[:4, 0], K.JOINT_BOUNDS[:4, 1])
        out = float(np.max(np.abs(q_start - q_now)))
        if out > self.view_start_clamp_rad:
            return False, ("view acquisition: current pose %.1f deg outside the planner's "
                           "joint bounds > view_start_clamp_deg %.1f"
                           % (np.degrees(out), np.degrees(self.view_start_clamp_rad)))
        traj, _, why = self._plan_to(q_view, "view acquisition", q_start=q_start)
        if traj is None:
            return False, "view acquisition: " + why
        blocked = self._clearance_path(traj, candidate['xyz'])
        if blocked:
            return False, "body_clearance: view acquisition move refused, " + blocked
        ok, why = self._execute(traj)
        if not ok:
            return False, "view acquisition move: " + why
        arrived = self._now()
        stamp = latest.stamp if latest is not None else -np.inf
        while rclpy.ok() and self._now() - arrived < self.view_reacquire_timeout_s:
            self._update_perception()
            self.ap.tick(self._now())
            latest = self.ap.latest
            if latest is not None and latest.stamp > stamp and tid in latest.targets:
                return True, ("target %s re-acquired %.2f s after reaching its scan "
                              "viewpoint" % (tid, self._now() - arrived))
            if latest is not None and latest.stamp > stamp:
                near = self._nearest_detection(latest, candidate['xyz'])
                if near is not None and near[1] <= self.view_reacquire_gate_m:
                    new_id, dist = near
                    candidate['id'] = self._current_target = self.ap.locked = new_id
                    return True, ("target %s re-acquired as track %s %.2f s after reaching its "
                                  "scan viewpoint: 3D distance %.4f m <= view_reacquire_gate_m "
                                  "%.3f" % (tid, new_id, self._now() - arrived, dist,
                                            self.view_reacquire_gate_m))
            self._sleep(0.05)
        return False, ("target %s lost: not re-acquired %.2f s after reaching its scan "
                       "viewpoint (view_reacquire_timeout_s %.2f)"
                       % (tid, self._now() - arrived, self.view_reacquire_timeout_s))

    def _sliver(self, tid, d):
        """None, or a description of why detection d is a sliver: measured
        radius below min_target_radius_fraction x the detector's fruit_radius_m
        -- its centre is on the visible part, not the fruit's (part B)."""
        if self.min_target_radius_fraction <= 0.0:
            return None
        if self._fruit_radius_m is None:
            self._fruit_radius_m = self._servo_param(
                "fruit_radius_m", 0.0, node=self.detector_node)
        r_meas = 0.5 * float(self._get_detection_attr(d, 'long_axis_m', 0.0) or 0.0)
        r_min = self.min_target_radius_fraction * self._fruit_radius_m
        if r_meas >= r_min:
            return None
        return ("target %s measured radius %.4f m < min_target_radius_fraction %.2f x "
                "fruit_radius_m %.4f = %.4f m" % (tid, r_meas, self.min_target_radius_fraction,
                                                   self._fruit_radius_m, r_min))

    def _sliver_check(self, candidate):
        """After the coarse leg (the viewpoint move): is the locked target
        still a sliver from the standoff? (ok, why)."""
        self._update_perception()
        latest = self.ap.latest
        target = latest.targets.get(self.ap.locked) if latest is not None else None
        if target is None:
            return False, "target %s not seen from the standoff" % self.ap.locked
        still = self._sliver(self.ap.locked, target["detection"])
        if still:
            return False, "still a sliver from the standoff: " + still
        return True, "no longer a sliver from the standoff (was: %s)" % candidate['sliver']

    def _nearest_detection(self, frame, xyz):
        """(track id, base-frame distance) of the frame's detection nearest
        xyz, among those with a valid 3D point; None if there is none."""
        best = None
        for tid, target in frame.targets.items():
            d = target["detection"]
            if not self._get_detection_attr(d, 'table_frame_valid', False):
                continue
            p = np.array([self._get_detection_attr(d, k) for k in
                          ('table_x_m', 'table_y_m', 'table_z_m')], dtype=float)
            if not np.all(np.isfinite(p)):
                continue
            dist = float(np.linalg.norm(p - np.asarray(xyz, float)))
            if best is None or dist < best[1]:
                best = (tid, dist)
        return best

    def _observe_frame(self, frame):
        """approach_body_clearance: every detection with a base-frame point
        into the fruit map, except the locked target's, which is kept apart."""
        if getattr(self, "transit_planner", "legacy") == "map":
            # D-84: every fruit the detector places in 3-D is an obstacle of
            # the traversal map's queries (the target is excluded per query)
            for tid, target in frame.targets.items():
                d = target["detection"]
                xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                                self._get_detection_attr(d, 'table_y_m'),
                                self._get_detection_attr(d, 'table_z_m')], float)
                if (self._get_detection_attr(d, 'table_frame_valid', False)
                        and np.all(np.isfinite(xyz))):
                    r = 0.5 * float(self._get_detection_attr(d, 'long_axis_m', 0.0) or 0.0)
                    self._fruit_seen.add(xyz, r if r > 0.0 else cultivar.fruit_radius_m())
        if not getattr(self, "approach_body_clearance", False):
            return
        for tid, target in frame.targets.items():
            d = target["detection"]
            xyz = np.array([self._get_detection_attr(d, 'table_x_m'),
                            self._get_detection_attr(d, 'table_y_m'),
                            self._get_detection_attr(d, 'table_z_m')], float)
            if not self._get_detection_attr(d, 'table_frame_valid', False) or not np.all(np.isfinite(xyz)):
                continue
            if tid == self.ap.locked:
                self._target_live_xyz = xyz
                continue
            self._fruit_map.add(xyz, 0.5 * float(self._get_detection_attr(d, 'long_axis_m', 0.0) or 0.0))

    def _trusses(self):
        """The scene's truss cylinders as covering spheres in base_link,
        loaded once: (centres, radii, labels)."""
        if self._truss is None:
            sdf = self.search_config.search_scene_sdf
            try:
                seg, names = AC.truss_cylinders(sdf, self.approach_clearance_truss_pattern)
            except Exception as exc:
                seg, names = np.zeros((0, 7)), []
                self.get_logger().error("approach clearance: no trusses from %r: %s" % (sdf, exc))
            seg[:, 0:3] -= self.base_off
            seg[:, 3:6] -= self.base_off
            c, r, idx = AC.segment_spheres(seg)
            self._truss = (c, r, ["truss %s" % names[i] for i in idx])
            self.get_logger().info(
                "approach clearance: %d truss cylinders matching %r in %s -> %d covering spheres"
                % (len(seg), self.approach_clearance_truss_pattern, sdf, len(c)))
        return self._truss

    def _clearance_check(self, target_xyz, q=None):
        """approach_body_clearance: None, or why the arm at q (default: now)
        is closer than approach_clearance_margin_m to a neighbouring fruit or
        a truss, with the measured clearance, the body and the obstacle."""
        if not self.approach_body_clearance or self.q is None:
            return None
        if self._planner is None:
            if not getattr(self, "_clearance_warned", False):
                self._clearance_warned = True
                self.get_logger().warn("approach clearance NOT checked: no collision guard "
                                       "(search planner unavailable: %s)"
                                       % getattr(self, "_planner_error", None))
            return None
        c, r = self._fruit_map.neighbours(target_xyz, self.view_reacquire_gate_m)
        if self._target_live_xyz is not None and len(c):
            keep = np.linalg.norm(c - self._target_live_xyz, axis=1) > self.view_reacquire_gate_m
            c, r = c[keep], r[keep]
        tc, tr, tl = self._trusses()
        q_now = np.asarray(self.q, float)
        q = q_now if q is None else np.r_[np.asarray(q, float)[:4], q_now[4:]]
        hit = AC.body_clearance(self._planner.guard, q, np.vstack([c, tc]), np.r_[r, tr],
                                ["fruit at (%.3f, %.3f, %.3f)" % tuple(x) for x in c] + tl)
        if hit is None or hit[0] >= self.approach_clearance_margin_m:
            return None
        return ("%s %.4f m from %s < approach_clearance_margin_m %.3f (%d neighbouring fruit, "
                "%d truss spheres)" % (hit[1], hit[0], hit[2], self.approach_clearance_margin_m,
                                       len(c), len(tc)))

    def _clearance_path(self, traj, target_xyz):
        """_clearance_check at every point of a planned trajectory."""
        for i, qq in enumerate(traj):
            why = self._clearance_check(target_xyz, q=qq)
            if why:
                return "point %d of %d: %s" % (i, len(traj), why)
        return None

    def _skip_clearance(self, candidate, leg, why):
        ok_r, why_r = self._retreat_to_standoff(candidate['xyz'], stage="clearance_retreat")
        self._skipped_clearance.append(dict(
            target=self._current_target, name=self._current_target_name,
            xyz=[float(v) for v in candidate['xyz']], leg=leg,
            why=why, retreat_ok=ok_r, retreat=why_r))
        self._publish_fsm_state()
        self.get_logger().error(
            "%s approach stopped: %s; skipped_clearance %s; retreat %s (%s)"
            % (leg.capitalize(), why, self._current_target,
               "completed" if ok_r else "FAILED", why_r))

    def _retry_after_loss(self, candidate, leg, lost):
        """T3.6: after a loss, back out to the standoff and try ONE viewpoint
        change -- the joint pose the scan saw this target from, with the same
        re-acquisition by ID or 3D position as view acquisition. True = the
        target is back and the approach may restart."""
        ok_r, why_r = self._retreat_to_standoff(candidate['xyz'], stage="retention_retreat")
        self._set_stage("retention_view", "%s leg lost target %s: %s" % (leg, self._current_target, lost))
        # in view again after the retreat: done; otherwise back to the scan
        # viewpoint (a different view of it) and re-acquire there
        ok, why = self._acquire_view(candidate)
        self._retention.append(dict(target=self._current_target, leg=leg, lost=lost,
                                    retreat_ok=ok_r, reacquired=ok, why=why, t=self._now()))
        self.get_logger().info("target retention after the %s leg: %s (retreat %s: %s)"
                               % (leg, why, "ok" if ok_r else "FAILED", why_r))
        return ok

    def _abort_lost_target(self, candidate, leg, lost):
        ok_r, why_r = self._retreat_to_standoff(candidate['xyz'])
        self._lost_target_aborts += 1
        self._lost_target.append(dict(
            target=self._current_target, name=self._current_target_name,
            xyz=[float(v) for v in candidate['xyz']], leg=leg,
            why=lost, retreat_ok=ok_r, retreat=why_r))
        self._publish_fsm_state()
        self.get_logger().error(
            "%s approach failed: %s; lost_target %s; retreat %s (%s)"
            % (leg.capitalize(), lost, self._current_target,
               "completed" if ok_r else "FAILED", why_r))

    # ------------------------------------------------ traversal map (D-84)
    def _transit_map(self):
        """The traversal map, built (or loaded from its cache) on first use.
        None, with the reason logged once, when it cannot be built."""
        if self._tmap is not None or self._tmap_error is not None:
            return self._tmap
        t0 = self.get_clock().now().nanoseconds * 1e-9
        try:
            guard = getattr(getattr(self, "_planner", None), "guard", None)
            if guard is None:
                from visual_servo_control.search_motion import CollisionGuard
                c = self.search_config
                guard = CollisionGuard(self._robot_xml, c.search_scene_sdf,
                                       c.search_scene_mesh_root, self.base_off,
                                       self.joint_names, self.grip_open, c)
            half = V.MOUNT_BOX_HALF_XY + V.MOUNT_MARGIN
            mid = 0.5 * (V.MOUNT_BOX_TOP_Z + V.MOUNT_BOX_BOTTOM_Z)
            ped = ((0.0, 0.0, mid), (half, half, 0.5 * (V.MOUNT_BOX_TOP_Z - V.MOUNT_BOX_BOTTOM_Z)))
            self._tmap = TM.from_guard(
                guard, self.base_off, V.LIMITS,
                lambda q: K.jaw_position(q, self.gripper_len),
                cache_dir=self.transit_map_cache_dir, pedestal=ped,
                scene_sdf=self.search_config.search_scene_sdf,
                mesh_root=self.search_config.search_scene_mesh_root or None,
                limit_margin=self.cmd.margin + 0.01, vmax=self.transit_vmax,
                soft_m=self.transit_map_soft_m, soft_w=self.transit_map_soft_w)
            self.get_logger().info(
                "transit map ready in %.1f s (sim): %s"
                % (self.get_clock().now().nanoseconds * 1e-9 - t0, json.dumps(self._tmap.stats)))
        except Exception as exc:                          # noqa: BLE001
            self._tmap_error = str(exc)
            self.get_logger().error("transit map unavailable (%s); transit legs use the "
                                    "legacy sequences" % exc)
        return self._tmap

    def _map_spheres(self, exclude_xyz=None, exclude_gate_m=None):
        """Fruit the detector has reported, as obstacle spheres for a map
        query: not the fruit at exclude_xyz (the one in the jaw, or the
        target), not completed sites, not fruit in the bucket."""
        gate = self.view_reacquire_gate_m if exclude_gate_m is None else exclude_gate_m
        out = []
        for xyz, r in zip(self._fruit_seen.xyz, self._fruit_seen.r):
            if exclude_xyz is not None and np.linalg.norm(xyz - exclude_xyz) <= gate:
                continue
            if any(np.linalg.norm(xyz - c) <= self.search_config.completed_target_exclusion_m
                   for c in self._completed_xyz):
                continue
            if (self._bucket_pose is not None
                    and np.linalg.norm(xyz[:2] - self._bucket_pose[:2]) <= self.harvested_zone_m):
                continue
            out.append((np.asarray(xyz, float), float(r) + self.transit_fruit_margin_m))
        return out

    def _lifted(self, q, dz):
        """The pose with the jaw dz straight above where q has it, tool pitch
        nearest q's, inside the command margin; None when none solves."""
        q = np.asarray(q, float)[:4]
        p = K.jaw_position(q, self.gripper_len) + np.array([0.0, 0.0, dz])
        m = self.cmd.margin + 0.01
        pitch0 = float(np.degrees(V.tool_pitch(q)))
        best = None
        for sd in range(-180, 181, 2):
            qq, _ = K.ik(p, np.radians(sd), self.gripper_len)
            if (qq is None or np.any(qq < V.LIMITS[:4, 0] + m)
                    or np.any(qq > V.LIMITS[:4, 1] - m)):
                continue
            off = abs((sd - pitch0 + 180.0) % 360.0 - 180.0)
            if best is None or off < best[0]:
                best = (off, qq)
        return None if best is None else best[1]

    def _plan_via_lift(self, tm, q0, q1, spheres, carry_r, info0):
        """tm.plan with the unreachable end(s) replaced by a pose lifted
        transit_lift_steps_m above it; (path, info) or (None, info0). The
        vertical segment may hold its own end's clearance near that end only
        (transit_map.segment_cost)."""
        for dz in self.transit_lift_steps_m:
            a = self._lifted(q0, dz) if "start" in info0["why"] else None
            b = self._lifted(q1, dz) if "goal" in info0["why"] else None
            if ("start" in info0["why"] and a is None) or ("goal" in info0["why"] and b is None):
                continue
            if a is not None:
                ra = min(tm.hard_m, tm.clearance(q0, spheres, carry_r)) - 1e-6
                if tm.segment_cost(q0, a, spheres, carry_r, relax_a=ra)[0] is None:
                    continue
            if b is not None:
                rb = min(tm.hard_m, tm.clearance(q1, spheres, carry_r)) - 1e-6
                if tm.segment_cost(b, q1, spheres, carry_r, relax_b=rb)[0] is None:
                    continue
            path, info = tm.plan(q0 if a is None else a, q1 if b is None else b,
                                 spheres=spheres, carry_r=carry_r,
                                 start_relax_m=self.transit_map_relax_m)
            if path is None:
                continue
            path = ([q0] if a is not None else []) + list(path) + ([q1] if b is not None else [])
            info = dict(info, via="%s+lift %.2f m" % (info.get("via"), dz))
            return path, info
        return None, info0

    def _map_leg(self, q_goal, label, spheres=None, carry_r=0.0):
        """Plan q_now -> q_goal on the traversal map, retime, execute.

        (ok, why). ok None = no plan (the caller falls back to its legacy
        sequence); False = a plan was executed and did not arrive."""
        tm = self._transit_map()
        if tm is None:
            return None, "no transit map: %s" % self._tmap_error
        q0 = np.asarray(self.q, float)[:4]
        q1 = np.asarray(q_goal, float)[:4]
        t_wall = self.get_clock().now().nanoseconds * 1e-9
        try:
            path, info = tm.plan(q0, q1, spheres=spheres, carry_r=carry_r,
                                 start_relax_m=self.transit_map_relax_m)
            if path is None and "reachable from the" in str(info.get("why")):
                # An end pose inside the bucket (or against the canopy) can
                # have no free lattice node within reach of a straight
                # joint-space segment. Leave / enter it vertically: lift the
                # jaw, plan between the lifted poses, keep the short vertical
                # segments (each is checked like any other).
                path, info = self._plan_via_lift(tm, q0, q1, spheres, carry_r, info)
        except Exception as exc:                          # noqa: BLE001
            return None, "%s: map planner raised %s" % (label, exc)
        if path is None:
            self.get_logger().warn("transit map: no %s path: %s" % (label, info.get("why")))
            return None, "%s: %s" % (label, info.get("why"))
        v_plan = self.transit_speed_frac * self.transit_vmax
        # The blend cuts each corner by up to |dv| * blend / 8, off the
        # polyline the planner checked: check what will be flown, and fall
        # back to a shorter blend, then to K.plan's stop at every waypoint
        # (which stays on the polyline).
        timing = None
        for blend in (self.transit_blend_s, 0.5 * self.transit_blend_s):
            traj, total_s = TM.retime(path, v_plan, self.plan_rate_hz, blend)
            ok_t, worst, at = tm.check_trajectory(traj, spheres, carry_r)
            if ok_t:
                timing = "blend %.2f s" % blend
                break
            self.get_logger().warn(
                "transit map: %s trajectory with blend %.2f s leaves the checked corridor by "
                "%.4f m at point %d of %d" % (label, blend, -worst, at, len(traj)))
        if timing is None:
            traj, total_s, _ = K.plan([np.asarray(w, float) for w in path], vmax=self.transit_vmax,
                                      rate_hz=self.plan_rate_hz)
            traj, timing = traj[1:], "stops at the waypoints"
        rec = dict(leg=label, waypoints=len(path), via=info.get("via"),
                   cost_s=round(float(info.get("cost", 0.0)), 3),
                   plan_time_s=round(float(total_s), 3),
                   legacy_time_same_waypoints_s=round(TM.quintic_time(path, self.transit_vmax), 3),
                   direct_quintic_s=round(TM.quintic_time([q0, q1], self.transit_vmax), 3),
                   min_clearance_m=round(float(info.get("min_clearance", float("nan"))), 4),
                   start_clearance=info.get("start_clearance"),
                   goal_clearance=info.get("goal_clearance"),
                   lazy_rounds=info.get("lazy_rounds"), removed_edges=info.get("removed_edges"),
                   blocked_nodes=info.get("blocked_nodes"), spheres=len(spheres or []),
                   carry_r=round(float(carry_r), 4), timing=timing,
                   wrist_roll_rad=round(float(self.q[4]) if np.size(self.q) > 4 else 0.0, 3),
                   sphere_list=[[round(float(v), 3) for v in c] + [round(float(r), 3)]
                                for c, r in (spheres or [])],
                   planning_sim_s=round(self.get_clock().now().nanoseconds * 1e-9 - t_wall, 3),
                   path=[np.round(p, 4).tolist() for p in path])
        self._transit_log.append(rec)
        self.get_logger().info("TRANSIT_PLAN " + json.dumps(rec))
        self._publish_plan(traj)
        ok, why = self._execute_blended(traj)
        if not ok:
            return False, "%s (map): %s" % (label, why)
        return True, "%s done (map, %d waypoints, %.2f s)" % (label, len(path), total_s)

    def _standoff_transit_leg(self, target_xyz):
        """D-71: joint-space transit to a standoff pose for target_xyz (base
        frame). (ok, why); ok False with why "no standoff pose" when none
        exists inside the margin, so the caller can fall back to PBVS."""
        standoff = max(0.0, self._servo_param("pregrasp_jaw_dist_m", 0.065))
        # Full margin first (outside the Eq. 15b zone); then half the zone,
        # because the detector's estimate of a fruit laid out at the full
        # margin can land a few mm outside it (MEASURED run 4: 7 mm).
        w = None
        for margin in (self.cmd.margin + self.joint_limit_zone_rad,
                       self.cmd.margin + 0.5 * self.joint_limit_zone_rad,
                       self.cmd.margin):
            w = V.standoff_witness(target_xyz, standoff, margin,
                                   prefer_q=np.asarray(self.q, float)[:4],
                                   gripper_len=self.gripper_len,
                                   elbow_min=self.standoff_elbow_min,
                                   base_z_range=self.standoff_base_z_range,
                                   camera_z_min=self.standoff_camera_z_min)
            if w is not None:
                break
        if w is None:
            return False, ("no standoff pose: %.3f m short of %s with every joint "
                           ">= %.3f rad inside its limits"
                           % (standoff, np.round(target_xyz, 3), margin))
        _, q_s, pitch = w
        self.get_logger().info(
            "Standoff transit to q=%s (pitch %d deg, standoff %.3f m, margin %.3f rad, "
            "max joint travel %.3f rad)"
            % (np.round(q_s, 3).tolist(), pitch, standoff, margin,
               float(np.max(np.abs(q_s - np.asarray(self.q, float)[:4])))))
        if self.transit_planner == "map":
            # the target itself is an obstacle on the way to its standoff
            spheres = self._map_spheres(exclude_xyz=np.asarray(target_xyz, float),
                                        exclude_gate_m=2.0 * self._radius_now())
            spheres.append((np.asarray(target_xyz, float), self._radius_now()))
            ok, why = self._map_leg(q_s, "standoff", spheres=spheres)
            if ok is not None:
                return (True, "standoff transit done (map)") if ok else (False, why)
        waypoints = [np.asarray(self.q, float)[:4]]
        waypoints += self._retract_waypoints(waypoints[0], q_s)
        waypoints.append(q_s)
        traj, _, why = K.plan(waypoints, vmax=self.transit_vmax, rate_hz=self.plan_rate_hz)
        if traj is None:
            return False, "standoff transit plan: %s" % why
        ok, why = self._execute_blended(traj)
        if not ok:
            return False, "standoff transit: %s" % why
        return True, "standoff transit done"

    def _retract_waypoints(self, q0, q_goal):
        """D-73: back the jaw out along its own tool axis, THEN turn the base.

        MEASURED run 5: from home a straight joint-space line to a standoff at
        base_z +0.47/+0.53 rad stopped base_z dead at 0.084 rad (the jaw
        against the main stem, debug frame at sim 65.6 s) while the other
        joints arrived, so the leg failed "0.445 rad off on base_z". Retract
        up to standoff_transit_retract_m at the current yaw, turn base_z
        there, then go to the goal. Empty list when the yaw change is small or
        no retracted pose solves inside LIMITS.
        """
        d = self.standoff_transit_retract_m
        q0 = np.asarray(q0, float)[:4]
        if d <= 0.0 or abs(float(q_goal[0]) - float(q0[0])) < 0.05:
            return []
        # From home the arm is folded and the straight -tool retract at the
        # same pitch does not solve, so search: back along -tool, toward the
        # base, toward the base and up (the stem is vertical, so straight up
        # does not clear it); any pitch; least joint travel; longest d first.
        jaw = K.jaw_position(q0, self.gripper_len)
        radial = np.array([jaw[0], jaw[1], 0.0])
        radial /= max(np.linalg.norm(radial), 1e-9)
        dirs = (("-tool", -K.tool_axis(q0)), ("-radial", -radial),
                ("-radial+z", (np.array([0.0, 0.0, 1.0]) - radial) / np.sqrt(2.0)))
        q_r = None
        for dd in (d, 0.75 * d, 0.5 * d):
            best = None
            for name, u in dirs:
                p_r = jaw + dd * u
                for sd in range(-180, 181, 2):
                    q, _ = K.ik(p_r, np.radians(sd), self.gripper_len)
                    if (q is None or np.any(q < V.LIMITS[:4, 0] + self.cmd.margin)
                            or np.any(q > V.LIMITS[:4, 1] - self.cmd.margin)):
                        continue
                    cost = float(np.max(np.abs(q - q0)))
                    if best is None or cost < best[0]:
                        best = (cost, q, name, dd)
            if best is not None:
                q_r = best[1]
                self.get_logger().info(
                    "standoff transit: retract %.3f m %s (joint travel %.3f rad), "
                    "turn base_z there" % (best[3], best[2], best[0]))
                break
        if q_r is None:
            self.get_logger().warn("standoff transit: no retract pose up to %.3f m back; "
                                   "going direct" % d)
            return []
        q_turn = np.array(q_r, float)
        q_turn[0] = float(q_goal[0])
        return [np.asarray(q_r, float), q_turn]

    def _coarse_approach_pbvs(self, target_xyz):
        """Coarse approach via PBVS until within switch radius (or, with
        standoff_transit, the D-71 joint-space transit instead)."""
        if self.standoff_transit:
            ok, why = self._standoff_transit_leg(target_xyz)
            self.get_logger().info("Coarse leg: %s" % why)
            if ok:
                return True, why
            if not why.startswith("no standoff pose"):
                return False, why
            self.get_logger().warn("Coarse leg: %s; falling back to PBVS" % why)
        self.get_logger().info("Coarse PBVS approach to %s" % np.round(target_xyz, 3))
        
        # Enable PBVS servo (or hybrid with PBVS dominant)
        if self.pick_diagnostics:
            self.converged = False
            if not self._servo_switch(True):
                return False, "coarse servo enable not acknowledged"
        else:
            self._enable(True)
            self._servo_owned = True
        
        # Wait for convergence or switch radius
        start = self._now()
        exit_reason = "timeout"
        seen, lost, blocked = [start, -np.inf], None, None
        while rclpy.ok() and self._now() - start < self.servo_timeout:
            self._update_perception()
            self.ap.tick(self._now())
            lost = self._target_lost(seen)
            if lost:
                exit_reason = "target_lost"
                break
            blocked = self._clearance_check(target_xyz)
            if blocked:
                exit_reason = "body_clearance"
                break
            
            # Check distance to target
            jaw = K.jaw_position(self.q, self.gripper_len)
            dist = float(np.linalg.norm(target_xyz - jaw))
            
            if dist <= self.picking_switch_radius_m:
                self.get_logger().info("Within switch radius (%.3f m), switching to IBVS" % dist)
                exit_reason = "switch_radius"
                break
            
            if self.converged:
                self.get_logger().info("PBVS converged at distance %.3f m" % dist)
                exit_reason = "converged"
                break
            
            self._sleep(0.05)
        
        stopped = self._servo_switch(False)
        if lost:
            return False, "target_lost: " + lost
        if blocked:
            return False, "body_clearance: " + blocked
        if self.pick_diagnostics:
            self.get_logger().info("COARSE_APPROACH_DIAGNOSTIC " + json.dumps(dict(
                stamp=self._now(), elapsed_s=self._now()-start,
                exit_reason=exit_reason, distance_m=dist,
                switch_radius_m=self.picking_switch_radius_m)))
            if not stopped or exit_reason == "timeout":
                return False, "coarse approach " + (exit_reason if stopped else "stop not acknowledged")
        return True, "coarse approach done"

    def _fine_approach_ibvs(self, target_xyz):
        """Fine approach to the existing servo goal; log before any advance."""
        self.get_logger().info("Fine IBVS approach to %s" % np.round(target_xyz, 3))
        
        # Enable IBVS/hybrid servo
        if self.pick_diagnostics:
            self.converged = False
            if not self._servo_switch(True):
                self._log_fine_geometry("enable_not_acknowledged", 0.0, False)
                return False, "fine servo enable not acknowledged"
        else:
            self._enable(True)
            self._servo_owned = True
        
        # Wait for convergence with stationary target check
        start = self._now()
        exit_reason = "timeout"
        pregrasp = self._servo_param("pregrasp_jaw_dist_m", 0.065) if self.pick_diagnostics else None
        
        seen, lost, blocked = [start, -np.inf], None, None
        while rclpy.ok() and self._now() - start < self.servo_timeout:
            self._update_perception()
            self.ap.tick(self._now())
            lost = self._target_lost(seen)
            if lost:
                exit_reason = "target_lost"
                break
            blocked = self._clearance_check(target_xyz)
            if blocked:
                exit_reason = "body_clearance"
                break
            
            if self.converged and self.ap.latest and self.ap.locked in self.ap.latest.targets:
                # Check target velocity in pixels
                target = self.ap.latest.targets[self.ap.locked]
                # Note: actual pixel velocity check would need tracker history
                # For now, rely on converged flag + loss==0
                if self.ap.loss == 0:
                    self.get_logger().info("IBVS converged, target stationary")
                    exit_reason = "converged"
                    break
            
            self._sleep(0.05)
        
        converged = self.converged
        stopped = self._servo_switch(False)
        if not rclpy.ok():
            exit_reason = "shutdown"
        elif not stopped:
            exit_reason = "stop_not_acknowledged"
        if lost:
            return False, "target_lost: " + lost
        if blocked:
            return False, "body_clearance: " + blocked
        if self.pick_diagnostics:
            self._log_fine_geometry(exit_reason, self._now()-start, converged, pregrasp)
            if exit_reason != "converged":
                return False, "fine approach " + exit_reason
        elif self.approach_timeout_abort and exit_reason != "converged":
            return False, ("approach_timeout: fine approach ended '%s' after %.1f s (sim), "
                           "servo_timeout_s %.1f, converged=%s"
                           % (exit_reason, self._now() - start, self.servo_timeout, converged))
        return True, "fine approach done"

    def _log_fine_geometry(self, exit_reason, elapsed_s, converged, pregrasp=None):
        """Source-labelled base-frame evidence; never a control correction."""
        q = np.array(self.q, copy=True)
        jaw, axis = K.jaw_position(q, self.gripper_len), K.tool_axis(q)
        centre = np.asarray(self._current_target_xyz, dtype=float)
        residual = centre-jaw
        along = float(residual @ axis)
        target = (self.ap.latest.targets.get(self.ap.locked)
                  if self.ap.latest else None)
        radius, measured = None, None
        if target:
            det = target["detection"]
            measured = [float(self._get_detection_attr(det, "table_%s_m" % a))
                        for a in ("x", "y", "z")]
            radius = target.get("radius_m")
            if radius is None:
                radius = next((t["r_obs_mm"]*1e-3 for t in target["metrics"].get("tracks", [])
                               if t["id"] == self.ap.locked and t.get("r_obs_mm") is not None), None)
        poses = self._fruit_poses()
        truth = poses.get(self._current_target_name)
        truth_base = truth-self.base_off if truth is not None else None
        error = self._last_servo_error
        data = dict(stamp=self._now(), elapsed_sim_s=elapsed_s,
                    target_source=self.target_source, target_id=self._current_target,
                    simulator_name=self._current_target_name, frame_id="base_link",
                    tcp_definition="jaw_centre_fk", tcp_base_m=jaw.tolist(),
                    gripper_len_m=self.gripper_len, gripper_cx_m=K.GRIPPER_CX,
                    joint_stamp=self._joint_stamp, q_rad=q.tolist(),
                    ranked_fruit_centre_base_m=centre.tolist(),
                    measured_fruit_centre_base_m=measured, fruit_radius_m=radius,
                    residual_target_minus_tcp_base_m=residual.tolist(),
                    residual_norm_m=float(np.linalg.norm(residual)),
                    residual_axial_m=along,
                    residual_lateral_m=float(np.linalg.norm(residual-along*axis)),
                    pregrasp_jaw_dist_m=pregrasp, verify_distance_m=self.verify_distance_m,
                    truth_fruit_centre_base_m=truth_base.tolist() if truth_base is not None else None,
                    truth_residual_base_m=(truth_base-jaw).tolist() if truth_base is not None else None,
                    servo_error_px=error[1] if error else None,
                    servo_error_norm_px=float(np.linalg.norm(error[1])) if error else None,
                    servo_error_stamp=error[0] if error else None,
                    servo_state=self._last_servo_state, converged=converged,
                    exit_reason=exit_reason, perception_state=self.ap.state,
                    target_loss_frames=self.ap.loss)
        self.get_logger().info("FINE_APPROACH_DIAGNOSTIC " + json.dumps(data))

    def _verify_grasp_distance(self):
        """Verify the jaw is at its pre-grasp standoff, within verify_distance_m.

        This runs BEFORE the open-loop advance, at the pose the servo law
        converges to, and that pose is deliberately pregrasp_jaw_dist_m short
        of the fruit (see ibvs_node: p* = jaw + advance * tool_axis). Comparing
        the raw jaw-to-fruit distance with verify_distance_m therefore rejects
        every correctly converged approach whenever the threshold is below the
        standoff (0.050 < 0.065: a converged pick measured 0.0626 m and was
        refused). What the gate has to bound is the gap the advance will NOT
        close, so the standoff -- read off the running servo, the same number
        the advance flies -- is taken out first.
        """
        verify_dist = getattr(self, 'verify_distance_m', 0.05)
        if self._current_target is None or self._current_target_xyz is None:
            return False, "no current target"

        jaw = K.jaw_position(self.q, self.gripper_len)
        dist = float(np.linalg.norm(self._current_target_xyz - jaw))
        standoff = max(0.0, self._servo_param("pregrasp_jaw_dist_m", 0.065))
        excess = dist - standoff

        self.get_logger().info(
            "Verify distance: %.4f m = standoff %.3f m %+.4f m (threshold: %.3f m)"
            % (dist, standoff, excess, verify_dist))

        if excess <= verify_dist:
            return True, "distance verified (%.4f m)" % dist
        return False, ("distance %.4f m is %.4f m beyond the %.3f m standoff "
                       "> threshold %.3f m" % (dist, excess, standoff, verify_dist))

    def _retreat_after_contact(self, jaw_standoff, approach):
        """Back out of a contact along the approach axis, without the guard.

        The guard is deliberately OFF for this leg: the finger is still loaded
        when it starts, and a guarded retreat would refuse to move away from
        the very contact it is escaping.
        """
        self._set_stage("contact_retreat")
        self._hold_still(self.arrive_settle_s)
        jaw = K.jaw_position(self.q, self.gripper_len)
        travelled = float((jaw - np.asarray(jaw_standoff, float)) @ approach)
        back = (self.contact_retreat_distance if self.contact_retreat_distance > 0.0
                else max(0.0, travelled))
        if back <= self.arrive_tol_m:
            trip_peak, self._trip_peak = self._trip_peak, None
            return True, ("already at standoff (%.4f m in); peak after trip %.2f N"
                          % (travelled, trip_peak or 0.0))
        ok, why = self._move_jaw_to(jaw - back * approach, self.advance_speed,
                                    follow_line=True)
        _, peak, _ = self._contact_load()
        trip_peak, self._trip_peak = self._trip_peak, None
        return ok, ("%s; backed out %.4f m, finger load now %.2f N; peak after "
                    "trip %.2f N" % (why, back, peak, trip_peak or 0.0))

    def _place_approach_outer_surface(self):
        """Approach bucket with outer_surface objective (release near rim)."""
        if self._bucket_pose is None:
            self._query_bucket_pose()
        
        # D-106: the transit goal over the bucket (legacy: jaw 0.010 m above the rim)
        approach_xyz = self._rim_approach_point()

        self.get_logger().info("Place approach to bucket rim: %s" % np.round(approach_xyz, 3))

        drop_xyz = self._drop_point()
        if self.transit_planner == "map" and not self.legacy_place_path:
            # D-84: one planned leg from where the detach ended to the drop
            # pose, the carried fruit and the other fruit in the query.
            q_drop, info = self._drop_pose_map(drop_xyz, self._radius_now())
            if q_drop is None:
                self.get_logger().warn("place (map): no IK for the drop point %s: %s"
                                       % (np.round(drop_xyz, 3), info.get("reason")))
            else:
                # the carried fruit's own sightings (its site, within one
                    # diameter: the detector's estimates of it differed by up
                    # to 27 mm between views, MEASURED run 10) are not obstacles
                ok, why = self._map_leg(
                    q_drop, "place", carry_r=self._radius_now(),
                    spheres=self._map_spheres(exclude_xyz=self._last_target_xyz,
                                              exclude_gate_m=2.0 * self._radius_now()))
                if ok:
                    return True, "place approach done (map)"
                self.get_logger().warn("place (map): %s; continuing with the legacy place path"
                                       % why)

        if self.legacy_place_path:
            ok, why = self._move_jaw_to(approach_xyz, self.advance_speed, follow_line=True)
        else:
            ok, why = self._place_backout_then_transit(approach_xyz)
        if not ok:
            return False, "place approach failed: %s" % why
        
        # Final descent to drop point (outer surface = slightly above bottom)
        if self.legacy_place_path:
            ok, why = self._move_jaw_to(drop_xyz, self.advance_speed, follow_line=True)
        else:
            # #19, last leg: the straight resolved-rate descent drove elbow_y
            # into its bound (MEASURED, T3/S37_place_seed2: "stalled 0.050 m
            # off target with elbow_y at a joint limit"; S3 the same at 0.048)
            # although the drop pose has an IK solution inside it. A
            # joint-space leg between the two IK poses keeps the jaw within a
            # few mm of the vertical (test_place_path).
            ok, why = self._joint_space_leg(drop_xyz, "descent")
        if not ok and self.place_release_xy_tol_m > 0.0:
            # D-78: a descent that stalls with the jaw still over the drop
            # point releases there; the fruit falls the rest of the way and the
            # placement record scores where it lands. MEASURED run 11: the
            # first carried fruit reached the rim and the descent stopped
            # "0.171 rad off on base_y".
            jaw = K.jaw_position(self.q, self.gripper_len)
            dxy = float(np.linalg.norm(jaw[:2] - drop_xyz[:2]))
            if dxy <= self.place_release_xy_tol_m and jaw[2] >= drop_xyz[2] - 0.005:
                self.get_logger().warn(
                    "place descent stopped (%s) with the jaw %.3f m from the drop point "
                    "in xy <= place_release_xy_tol_m %.3f and %.3f m above it: releasing here"
                    % (why, dxy, self.place_release_xy_tol_m, jaw[2] - drop_xyz[2]))
                ok = True
        if not ok:
            return False, "place descent failed: %s" % why
        
        return True, "place approach done"

    def _drop_point(self):
        """Where the jaw releases, base_link.

        place_drop_clearance_m < 0: bucket pose + 0.03 m, as before. Otherwise
        (D-87) the bucket floor's top + the fruit radius + that clearance,
        the floor read off /robot_description (the base-mounted bucket,
        ua_ibvs_sim.grasp_scoring.base_bucket_interior -- the same derivation
        the placement score uses). MEASURED run 10 (2026-11-10): floor top
        0.058 m above bucket_link, drop point 0.050 m: all three descents
        stopped ~0.047 m above the drop point with the fruit on the floor and
        released after the 3.0 s settle."""
        legacy = self._bucket_pose + np.array([0.0, 0.0, 0.03])
        if self.place_drop_clearance_m < 0.0:
            return legacy
        b = self._load_bucket_interior()
        if not b:
            return legacy
        z = b["mount"][2] + b["z_floor"] + self._radius_now() + self.place_drop_clearance_m
        if self.place_drop_spread:
            return self._spread_drop_point(b, z)
        return np.array([self._bucket_pose[0], self._bucket_pose[1], z])

    def _load_bucket_interior(self):
        """The base bucket's interior box and mount, read once from
        /robot_description (ua_ibvs_sim.grasp_scoring, the derivation the
        placement score uses); {} when the description has no base bucket."""
        if self._bucket_interior is None:
            try:
                from ua_ibvs_sim import grasp_scoring as GS
                box = GS.base_bucket_interior(self._robot_xml)
                _, xyz, yaw = GS.base_bucket_mount(self._robot_xml)
                self._bucket_interior = dict(box, mount=[float(v) for v in xyz], yaw=float(yaw))
                self.get_logger().info("drop point: base bucket interior %s"
                                       % json.dumps(self._bucket_interior))
            except Exception as exc:                      # noqa: BLE001
                self._bucket_interior = {}
                self.get_logger().warn("drop point: no base bucket in the robot description "
                                       "(%s); legacy drop and rim-approach points" % exc)
        return self._bucket_interior

    def _rim_approach_point(self):
        """D-106: the legacy-path transit goal over the bucket.

        legacy: bucket pose (TF, z 0.02) + 0.10 m = jaw z 0.12, only 0.010 m
        above the rim plane (mount z 0.0 + z_rim 0.110, /robot_description),
        so the carried fruit hangs below the rim over the bucket centre --
        where the first released fruit lies (every release without spread;
        the first spread point is the centre too), its top at about z_floor +
        2R = 0.108-0.117 m. MEASURED PP20 it7: the shoulder_y transit
        "arrival" failures (5 of 7 place failures) ended with the arm
        stationary, jaw at z 0.13 over the centre, shoulder / elbow / wrist
        efforts 4.98 / 5.0 / 3.27 N m: pressed down on something.
        above_rim: PP.rim_approach_z (rim + one fruit diameter, so the
        carried fruit clears the rim plane while its centre is up to R below
        the jaw centre; measured weld offsets were <= 0.0192 m)."""
        legacy = self._bucket_pose + np.array([0.0, 0.0, 0.10])
        if self.place_rim_approach != "above_rim":
            return legacy
        b = self._load_bucket_interior()
        if not b:
            return legacy
        return np.array([self._bucket_pose[0], self._bucket_pose[1],
                         PP.rim_approach_z(b["mount"][2], b["z_rim"], self._radius_now())])

    def _spread_drop_point(self, b, z):
        """D-96, Eq. (67): the release point spread over the bucket floor,
        base_link. The lattice is centred on the interior (bucket_link's
        origin, the frame base_bucket_interior is expressed in) and rotated by
        the mount's yaw; a candidate counts as reachable when some tool pitch
        solves IK inside the command margin there."""
        c, s_ = np.cos(b.get("yaw", 0.0)), np.sin(b.get("yaw", 0.0))
        rot = np.array([[c, -s_], [s_, c]])
        centre = np.array(b["mount"][:2], float)
        m = self.cmd.margin + 0.01

        def reachable(off):
            p_ = np.r_[centre + rot @ off, z]
            for sd in range(-180, 181, 2):
                q, _ = K.ik(p_, np.radians(sd), self.gripper_len)
                if (q is not None and np.all(q >= V.LIMITS[:4, 0] + m)
                        and np.all(q <= V.LIMITS[:4, 1] - m)):
                    return True
            return False

        R = self._radius_now()
        tm = self._transit_map() if self.place_spread_raise_max_m >= 0.0 else None
        raises = {}

        def low_drop(off):
            # D-108: reachable AND its drop pose clears within the raise cap
            if not reachable(off):
                return False
            best, cleared = self._drop_pose_search(
                np.r_[centre + rot @ off, z], R, self.place_spread_raise_max_m)
            raises[tuple(np.round(off, 4))] = (None if best is None else best[3] - z, cleared)
            return cleared

        off, detail = PP.spread_drop_offset(b["half_x"], b["half_y"], R,
                                            self.place_drop_clear_min_m, self._drop_offsets,
                                            low_drop if tm is not None else reachable)
        if tm is not None:
            refused = sorted("(%+.3f, %+.3f) %s" % (k[0], k[1], "no clear pose" if v[0] is None
                                                     else "clears only above +%.2f m" % v[0]
                                                     if not v[1] else "ok")
                             for k, v in raises.items() if not v[1])
            if detail.startswith("no spread"):
                self.get_logger().warn(
                    "drop point (D-108): no spread candidate clears within raise %.3f m (%s); "
                    "any reachable candidate instead" % (self.place_spread_raise_max_m,
                                                         "; ".join(refused) or "none tried"))
                off, detail = PP.spread_drop_offset(b["half_x"], b["half_y"], R,
                                                    self.place_drop_clear_min_m,
                                                    self._drop_offsets, reachable)
            elif refused:
                detail += ("; D-108 refused %d higher than raise %.3f m: %s"
                           % (len(refused), self.place_spread_raise_max_m, "; ".join(refused)))
        self._drop_offsets.append([float(off[0]), float(off[1])])
        xy = centre + rot @ off
        self.get_logger().info("drop point (D-96): %s -> base_link (%.3f, %.3f, %.3f)"
                               % (detail, xy[0], xy[1], z))
        return np.array([xy[0], xy[1], z])

    def _drop_pose_map(self, drop_xyz, carry_r):
        """D-87: the joint pose that releases over drop_xyz, chosen on the
        traversal map. (q, info) as _ik_inside_margin.

        _ik_inside_margin takes the tool pitch nearest straight down; over the
        base bucket that is ~108 deg (20 deg below horizontal), so the gripper
        body crosses the rim on its way in and the pose's clearance to the
        rim is negative (MEASURED 2026-11-10: -4 mm at jaw z 0.110 m; pilot 1
        stopped on the rim). Here every pitch that solves inside the command
        margin is scored by its clearance with the fruit in the jaw; the
        release height rises from drop_xyz in place_drop_raise_step_m steps
        until the best pitch clears by place_drop_clear_min_m, up to
        place_drop_raise_max_m. If none does, the best pose found is used.
        """
        if self._transit_map() is None:
            return self._ik_inside_margin(drop_xyz)
        best, _ = self._drop_pose_search(drop_xyz, carry_r, self.place_drop_raise_max_m)
        if best is None:
            return self._ik_inside_margin(drop_xyz)
        self.get_logger().info(
            "drop pose (map): jaw z %.3f m (drop point %.3f m), pitch %d deg, clearance %+.4f m "
            "with the fruit (wanted >= %.3f m), q=%s"
            % (best[3], float(drop_xyz[2]), best[2], best[0], self.place_drop_clear_min_m,
               np.round(best[1], 3).tolist()))
        return best[1], {"reason": "ok", "pitch_deg": best[2], "clearance_m": best[0],
                         "jaw_z_m": best[3]}

    def _drop_pose_search(self, drop_xyz, carry_r, raise_max):
        """D-87 search, shared with the D-108 spread gate: from drop_xyz up
        to raise_max in place_drop_raise_step_m steps, the best tool pitch's
        clearance on the traversal map with the fruit in the jaw. Returns
        (best, cleared): best = (clearance, q, pitch_deg, jaw_z) of the first
        level that clears place_drop_clear_min_m, else of the best level found
        (None if no pitch solves inside the command margin); cleared = whether
        some level cleared."""
        tm = self._transit_map()
        if tm is None:
            return None, False
        m = self.cmd.margin + 0.01
        best = None
        n = int(round(max(raise_max, 0.0) / max(self.place_drop_raise_step_m, 1e-6)))
        for k in range(n + 1):
            p = np.asarray(drop_xyz, float) + np.array([0.0, 0.0, k * self.place_drop_raise_step_m])
            level = None
            for sd in range(-180, 181, 2):
                q, _ = K.ik(p, np.radians(sd), self.gripper_len)
                if (q is None or np.any(q < V.LIMITS[:4, 0] + m)
                        or np.any(q > V.LIMITS[:4, 1] - m)):
                    continue
                d = tm.clearance(q, None, carry_r)
                if level is None or d > level[0]:
                    level = (d, q, sd, float(p[2]))
            if level is None:
                continue
            if level[0] >= self.place_drop_clear_min_m:
                return level, True
            if best is None or level[0] > best[0]:
                best = level
        return best, False

    def _place_backout_then_transit(self, approach_xyz):
        """#19: back out of the canopy along the pick's approach axis
        (place_path.backout_vector), then a joint-space transit to approach_xyz
        (the drop descent follows)."""
        jaw = K.jaw_position(self.q, self.gripper_len)
        R = self._radius_now()
        r_clear = self.reach_min - 2.0 * R
        r_now = float(np.hypot(jaw[0], jaw[1]))
        back = PP.backout_vector(jaw, self._last_approach, r_clear, R)
        if np.linalg.norm(back) > 1e-4:
            ok, why = self._move_jaw_to(jaw + back, self.advance_speed)
            self.get_logger().info(
                "place: backed out %.3f m along the approach (jaw radius %.3f -> %.3f m, "
                "clear radius reach_min %.3f - 2R %.4f = %.3f m): %s"
                % (np.linalg.norm(back), r_now,
                   float(np.hypot(*K.jaw_position(self.q, self.gripper_len)[:2])),
                   self.reach_min, 2.0 * R, r_clear, why))
            if not ok:
                # the purpose is the clear radius, not the 3-D end point: the
                # line along -approach also climbs, and a pinned joint can stop
                # the leg after the radius is already reached (MEASURED,
                # T3/S36_place_seed2: 0.261 -> 0.188 m against 0.185, then
                # "timed out 0.059 m short"). Within one fruit radius of r_clear
                # the jaw is still a radius in front of every pickable fruit.
                r_after = float(np.hypot(*K.jaw_position(self.q, self.gripper_len)[:2]))
                # D-98: which joint stopped it (D-97: two timeouts, cause unknown)
                q4 = np.asarray(self.q[:4], float)
                lo, hi = q4 - V.LIMITS[:4, 0], V.LIMITS[:4, 1] - q4
                k = int(np.argmin(np.minimum(lo, hi)))
                self.get_logger().info(
                    "place: back-out stop (D-98): q=%s, margin to lower %s, to upper %s rad; "
                    "nearest limit joint %d at %.4f rad (command margin %.4f); jaw %s, "
                    "back vector %s" % (np.round(q4, 4).tolist(), np.round(lo, 4).tolist(),
                                        np.round(hi, 4).tolist(), k, float(min(lo[k], hi[k])),
                                        self.cmd.margin,
                                        np.round(K.jaw_position(self.q, self.gripper_len), 4).tolist(),
                                        np.round(back, 4).tolist()))
                if r_after > r_clear + R and self.backout_radial_completion:
                    r_after, why = self._backout_radial(r_clear, R, why)
                if r_after > r_clear + R:
                    return False, "back-out: %s; jaw radius %.3f > clear %.3f + R %.4f" % (
                        why, r_after, r_clear, R)
                self.get_logger().warn(
                    "place: back-out stopped short (%s) but jaw radius %.3f <= clear %.3f "
                    "+ R %.4f: transit" % (why, r_after, r_clear, R))
        ok, why = self._joint_space_leg(approach_xyz, "transit")
        if not ok:
            return False, why
        return True, "backed out, transited"

    def _backout_radial(self, r_clear, R, why_first):
        """D-104: finish a stalled back-out RADIALLY: jaw to radius r_clear at the
        current yaw and height (PP.radial_clear_point), by the same
        resolved-rate leg. Returns (jaw radius after, reason).

        MEASURED PP20 it6 mod6: 4 of 5 place failures were the back-out along
        -approach (a lateral approach, handoff_lateral) stopped 0.007-0.028 m
        short with base_z at its lower limit (margin 0.018-0.020 rad): the
        leg's remaining motion was tangential, i.e. yaw past the limit. A
        radial leg needs no yaw. Offline (dev/it7_radial.py) the radial target
        was reached inside the command margin from all 5 logged stops.
        """
        jaw = K.jaw_position(self.q, self.gripper_len)
        target = PP.radial_clear_point(jaw, r_clear)
        ok, why = self._move_jaw_to(target, self.advance_speed)
        r_after = float(np.hypot(*K.jaw_position(self.q, self.gripper_len)[:2]))
        self.get_logger().info(
            "place: back-out radial completion (D-104): jaw radius %.3f -> %.3f m "
            "(target %.3f, accept <= clear %.3f + R %.4f); leg: %s"
            % (float(np.hypot(jaw[0], jaw[1])), r_after, r_clear, r_clear, R, why))
        why_all = "%s; radial completion (D-104): %s" % (why_first, why)
        # D-106: the radial leg can be refused by the camera-bar / pedestal
        # guard (MEASURED PP20 it7 base8 seed 5: jaw at z 0.122, both legs
        # "camera bar would hit the pedestal"). Raise the jaw at the same yaw
        # by each of backout_radial_lifts_m (total, from where it stopped) and
        # retry the radial leg. Offline from that stop (dev/it8_pedestal.py):
        # +0.02 m still refused at r 0.211, +0.04 m reached r 0.186.
        z0 = float(K.jaw_position(self.q, self.gripper_len)[2])
        for lift in self.backout_radial_lifts_m:
            if r_after <= r_clear + R:
                break
            here = K.jaw_position(self.q, self.gripper_len)
            ok_l, why_l = self._move_jaw_to(np.array([here[0], here[1], z0 + float(lift)]),
                                            self.advance_speed)
            here = K.jaw_position(self.q, self.gripper_len)
            ok, why = self._move_jaw_to(PP.radial_clear_point(here, r_clear), self.advance_speed)
            r_prev, r_after = float(np.hypot(here[0], here[1])), \
                float(np.hypot(*K.jaw_position(self.q, self.gripper_len)[:2]))
            self.get_logger().info(
                "place: back-out radial completion after a lift (D-106): lift %.3f m (%s), "
                "jaw radius %.3f -> %.3f m (accept <= clear %.3f + R %.4f); leg: %s"
                % (float(lift), why_l, r_prev, r_after, r_clear, R, why))
            why_all += "; lift %.3f m: %s" % (float(lift), why)
        return r_after, why_all

    def _joint_space_leg(self, jaw_xyz, label):
        """Joint-space move to the IK pose (tool pitch closest to vertical) of jaw_xyz."""
        q_goal, info = self._ik_inside_margin(jaw_xyz)
        if q_goal is None:
            return False, "%s: no IK for %s: %s" % (label, np.round(jaw_xyz, 3),
                                                    info.get("reason"))
        waypoints = [np.asarray(self.q, float)[:4]]
        if label == "transit":
            waypoints += self._lift_turn_waypoints(waypoints[0], q_goal)
        waypoints.append(q_goal)
        traj, _, why = K.plan(waypoints, vmax=self.transit_vmax, rate_hz=self.plan_rate_hz)
        if traj is None:
            return False, "%s plan: %s" % (label, why)
        ok, why = self._execute_blended(traj)
        if not ok:
            return False, "%s: %s" % (label, why)
        return True, "%s done" % label

    def _ik_inside_margin(self, jaw_xyz):
        """K.ik_best_pitch (pitch nearest straight down), but every joint at
        least the command margin + 0.01 rad inside LIMITS (D-78).

        MEASURED run 11: the descent's ik_best_pitch goal needed shoulder_y
        past 2.9122 (URDF 2.9322 less joint_limit_margin_rad), command_out held
        it there, and the leg failed "0.171 rad off on base_y". A goal the
        command layer will refuse is not a goal. Falls back to ik_best_pitch
        (and its reason) when no pitch fits inside the margin.
        """
        m = self.cmd.margin + 0.01
        best = None
        for sd in range(-180, 181, 2):
            q, _ = K.ik(np.asarray(jaw_xyz, float), np.radians(sd), self.gripper_len)
            if (q is None or np.any(q < V.LIMITS[:4, 0] + m)
                    or np.any(q > V.LIMITS[:4, 1] - m)):
                continue
            off = min(abs(sd - 180), abs(sd + 180))
            if best is None or off < best[0]:
                best = (off, q, sd)
        if best is not None:
            return best[1], {"reason": "ok", "pitch_deg": best[2]}
        return K.ik_best_pitch(tuple(jaw_xyz), self.gripper_len)

    def _lift_turn_waypoints(self, q0, q_goal):
        """D-77: lift the jaw, THEN turn base_z toward the bucket.

        MEASURED run 10 pick 1: after a clean back-out (jaw radius 0.186 m),
        the joint-space transit to the bucket rim stopped base_z 0.660 rad
        short (at about -0.47 of -1.13 rad) while the other joints arrived:
        the folded, low jaw swung into the crate beside the base. Lift
        place_transit_lift_m straight up at the current yaw (any pitch, least
        joint travel, inside LIMITS less the command margin), turn there, then
        go to the rim. Empty when the yaw change is small or no lift solves.
        """
        d = self.place_transit_lift_m
        q0 = np.asarray(q0, float)[:4]
        if d <= 0.0 or abs(float(q_goal[0]) - float(q0[0])) < 0.05:
            return []
        jaw = K.jaw_position(q0, self.gripper_len)
        for dd in (d, 0.75 * d, 0.5 * d):
            p_l = jaw + np.array([0.0, 0.0, dd])
            best = None
            for sd in range(-180, 181, 2):
                q, _ = K.ik(p_l, np.radians(sd), self.gripper_len)
                if (q is None or np.any(q < V.LIMITS[:4, 0] + self.cmd.margin + 0.01)
                        or np.any(q > V.LIMITS[:4, 1] - self.cmd.margin - 0.01)):
                    continue
                cost = float(np.max(np.abs(q - q0)))
                if best is None or cost < best[0]:
                    best = (cost, q)
            if best is not None:
                q_turn = np.array(best[1], float)
                q_turn[0] = float(q_goal[0])
                self.get_logger().info("place transit: lift %.3f m (joint travel %.3f rad), "
                                       "turn base_z %.3f -> %.3f there"
                                       % (dd, best[0], float(q0[0]), float(q_goal[0])))
                return [np.asarray(best[1], float), q_turn]
        self.get_logger().warn("place transit: no lift pose up to %.3f m; going direct" % d)
        return []

    def _return_to_intermediate(self):
        """Return to safe intermediate (non-singular) pose between cycles."""
        if self.intermediate_q is not None:
            q_goal = np.array(self.intermediate_q[:4])
        else:
            # Derive intermediate pose: slightly retracted from home
            q_goal = np.array(self.home_q[:4]).copy()
            q_goal[1] += 0.3  # pull shoulder back slightly
            q_goal[2] -= 0.3  # lower shoulder
        
        self.get_logger().info("Returning to intermediate pose")

        if self.transit_planner == "map":
            ok, why = self._map_leg(
                q_goal, "return",
                spheres=self._map_spheres(exclude_xyz=self._last_target_xyz,
                                          exclude_gate_m=2.0 * self._radius_now()))
            if ok:
                return True, "returned to intermediate (map)"
            self.get_logger().warn("return (map): %s; legacy return" % why)

        q_now = np.asarray(self.q[:4])
        traj, _, why = K.plan([q_now, q_goal], vmax=self.transit_vmax, rate_hz=self.plan_rate_hz)
        if traj is None:
            return False, "planning intermediate failed: %s" % why
        
        ok, why = self._execute_blended(traj)
        if not ok:
            return False, "intermediate return failed: %s" % why
        
        return True, "returned to intermediate"

    def _log_summary(self):
        """Emit structured log/summary at end of run."""
        if not self.fsm_log_summary:
            return
        
        import json
        avg_cycle = float(np.mean(self._cycle_times)) if self._cycle_times else 0.0
        
        summary = {
            "picks_attempted": self._picks_attempted,
            "picks_succeeded": self._picks_succeeded,
            "picks_placed": self._picks_placed,
            "contact_aborts": self._contact_aborts,
            "lost_target_aborts": self._lost_target_aborts,
            "skipped_contact": self._skipped_contact,
            "lost_target": self._lost_target,
            "retention": getattr(self, "_retention", []),
            "skipped_sliver": self._skipped_sliver,
            "skipped_clearance": self._skipped_clearance,
            "success_rate": self._picks_succeeded / max(1, self._picks_attempted),
            "average_cycle_time_s": avg_cycle,
            "singularity_recovery_triggers": self._singularity_recovery_triggers,
            "total_cycles": len(self._cycle_times),
            "cycle_times": self._cycle_times,
        }
        
        self.get_logger().info("=== PICK-AND-PLACE SUMMARY ===")
        self.get_logger().info(json.dumps(summary, indent=2))
        
        # Publish as latched result for external tools
        self.pub_result.publish(String(data="SUMMARY | " + json.dumps(summary)))

    def _select_from_queue(self):
        """Select next target from pick queue."""
        if self._pick_queue_idx >= len(self._pick_queue):
            return None
        
        candidate = self._pick_queue[self._pick_queue_idx]
        self._pick_queue_idx += 1
        return candidate

    # ================================================================
    # MAIN FSM CYCLE (Phase 8)
    # ================================================================
    def _cycle_fsm(self):
        """Full pick-and-place FSM cycle."""
        if not rclpy.ok():
            return False
        
        if self.transit_planner == "map":
            # D-84: build (or load) the map before the first pick, not inside one
            self._transit_map()
        self._cycle_start_time = self._now()
        placed0 = self._picks_placed
        self._state_times = {}
        self._state_start_time = self._now()
        self._search_sweep_count = 0
        self._search_sweep_direction = 1
        
        # Publish initial state
        self._publish_fsm_state()
        
        # Phase 1: Home / de-singularize
        self._enter_state(self.State.HOME_DESINGULARIZE)
        ok, why = self._desingularize()
        if not ok:
            return self._finish("FAIL", "desingularize failed: %s" % why, self._fruit_poses())
        
        self._enter_state(self.State.VERIFY_NONSINGULAR)
        ok, why = self._verify_nonsingular()
        if not ok:
            return self._finish("FAIL", "verify nonsingular failed: %s" % why, self._fruit_poses())
        
        # Main picking loop
        while rclpy.ok() and self._picks_attempted < self.max_picks:
            # Phase 2: Blob search
            self._enter_state(self.State.BLOB_SEARCH)
            ok, why = self._blob_search()
            
            # Sweep if no blobs found
            while not ok and self._search_sweep_count < self.max_search_sweeps:
                self._enter_state(self.State.SEARCH_SWEEP)
                ok, why = self._search_sweep_step()
                if not ok:
                    break
                ok, why = self._blob_search()
            
            if not ok:
                self.get_logger().info("Search exhausted: %s" % why)
                break
            
            # Phase 3: Candidate ranking
            self._enter_state(self.State.CANDIDATE_RANKING)
            ok, why = self._candidate_ranking()
            if not ok and self.search_persist:
                ok, why = self._persist_search(why)
            if not ok:
                self.get_logger().info("No candidates: %s" % why)
                break
            
            # Phase 4-5: Process pick queue
            while (self._pick_queue_idx < len(self._pick_queue) and
                   self._picks_attempted < self.max_picks):
                candidate = self._select_from_queue()
                if candidate is None:
                    break
                
                self._current_target = candidate['id']
                # For oracle: candidate['id'] is fruit name (str); for detector: track ID (int)
                self._current_target_name = candidate['id']
                if (self.grasp_verify == "legacy" and self.grasp_verification_fix
                        and not isinstance(candidate['id'], str)):
                    poses = self._fruit_poses()
                    self._current_target_name = (min(poses, key=lambda name: np.linalg.norm(
                        poses[name]-self.base_off-candidate['xyz'])) if poses else None)
                self._current_target_xyz = candidate['xyz']
                # Candidate ranking is the Phase 8 handoff from perception to
                # manipulation.  Keep ActiveSearchRuntime's lock aligned with
                # the candidate being attempted; otherwise its next frame
                # publishes an empty managed-target array because it still
                # looks up the previous/None track ID.
                self.ap.locked = candidate['id']
                # D-72: the re-bind references belong to THIS target; the previous
                # target's last pixel must not capture a new id (MEASURED run 5: picks 2
                # and 3 both re-bound to track 16 against a stale pixel).
                self._last_target_uv = None
                self._last_target_xyz = np.asarray(candidate['xyz'], float).copy()
                self._handoff = None
                self._target_radius_m = None
                self.ap.loss = 0
                if self.pick_diagnostics:
                    self.ap.go("approach", "ranked target %s" % candidate['id'])
                self._picks_attempted += 1
                self._publish_fsm_state()
                
                self.get_logger().info("=== PICK %d: %s ===" % (self._picks_attempted, self._current_target))
                if self.transit_planner == "map":
                    # D-84: the map's fruit obstacles are THIS pick's sightings.
                    # Frames taken while a fruit rode in the jaw are drained at
                    # the next search and would leave phantom fruit along the
                    # carry path.
                    self._fruit_seen.clear()
                    if self.ap.latest is not None:
                        self._observe_frame(self.ap.latest)
                if self.approach_body_clearance:
                    # this pick's neighbours: what is in view now, then live
                    self._fruit_map.clear()
                    self._target_live_xyz = None
                    if self.ap.latest is not None:
                        self._observe_frame(self.ap.latest)
                
                # Coarse approach (PBVS), with the target in view first
                if self.view_acquisition:
                    ok, why = self._acquire_view(candidate)
                    self.get_logger().info("View acquisition: %s" % why)
                    if not ok and why.startswith("body_clearance"):
                        self._skip_clearance(candidate, "view", why)
                        continue
                    if not ok:
                        self._abort_lost_target(candidate, "view", why)
                        continue
                # T3.6 target retention: one viewpoint change, then the approach
                # restarts from the coarse leg; False = abandon on the first loss
                retry = self.target_retention
                proceed = False
                while True:
                    self._enter_state(self.State.COARSE_APPROACH)
                    ok, why = self._coarse_approach_pbvs(candidate['xyz'])
                    if not ok and why.startswith("target_lost"):
                        if retry and self._retry_after_loss(candidate, "coarse", why):
                            retry = False
                            continue
                        self._abort_lost_target(candidate, "coarse", why)
                        break
                    if not ok and why.startswith("body_clearance"):
                        self._skip_clearance(candidate, "coarse", why)
                        break
                    if not ok:
                        self.get_logger().error("Coarse approach failed: %s" % why)
                        break  # Try next candidate
                    if candidate.get('sliver'):
                        ok, why = self._sliver_check(candidate)
                        self.get_logger().info("Sliver check: %s" % why)
                        if not ok:
                            ok_r, why_r = self._retreat_to_standoff(candidate['xyz'])
                            self._skipped_sliver.append(dict(
                                target=self._current_target, xyz=[float(v) for v in candidate['xyz']],
                                why=why, retreat_ok=ok_r, retreat=why_r))
                            self.get_logger().warn("target %s skipped: %s; retreat %s (%s)"
                                                   % (self._current_target, why,
                                                      "completed" if ok_r else "FAILED", why_r))
                            break

                    # Fine approach (IBVS)
                    self._enter_state(self.State.FINE_APPROACH)
                    ok, why = self._fine_approach_ibvs(candidate['xyz'])
                    if not ok and why.startswith("target_lost"):
                        if retry and self._retry_after_loss(candidate, "fine", why):
                            retry = False
                            continue
                        self._abort_lost_target(candidate, "fine", why)
                        break
                    if not ok and why.startswith("body_clearance"):
                        self._skip_clearance(candidate, "fine", why)
                        break
                    if not ok and why.startswith("approach_timeout"):
                        ok_r, why_r = self._retreat_to_standoff(candidate['xyz'],
                                                                stage="timeout_retreat")
                        self.get_logger().error(
                            "Fine approach aborted, no advance: %s; retreat %s (%s)"
                            % (why, "completed" if ok_r else "FAILED", why_r))
                        break
                    if not ok:
                        self.get_logger().error("Fine approach failed: %s" % why)
                        break
                    proceed = True
                    break
                if not proceed:
                    continue

                # Verify distance
                ok, why = self._verify_grasp_distance()
                if not ok:
                    self.get_logger().error("Distance verify failed: %s" % why)
                    continue
                
                # Grasp
                before_advance = (self._fruit_poses() if self.grasp_verify == "legacy"
                                  and self.grasp_verification_fix else None)
                self._enter_state(self.State.GRASP)
                jaw0 = K.jaw_position(self.q, self.gripper_len)
                # At the pre-grasp pose the visual target is deliberately one
                # standoff away from the jaw.  Use that measured base-frame
                # gap for the short open-loop leg rather than assuming the
                # nominal tool z axis points exactly through the target.  The
                # latter can be several centimetres off after Hybrid's
                # camera/range handover, leaving the endpoint correction at a
                # joint limit even though the target passed distance verify.
                aim_xyz = np.asarray(candidate['xyz'], dtype=float)
                aim_from_handoff = False
                if self.radius_adapt and self._handoff:
                    hold = self._handoff.get("hold") or {}
                    if hold.get("in_use") and hold.get("R_hat_m"):
                        self._target_radius_m = float(hold["R_hat_m"])
                        self.get_logger().info(
                            "radius_adapt: this fruit's held radius %.4f m (prior %.4f m, "
                            "median of %d frames) for the slow zone, clear radius and carry"
                            % (self._target_radius_m, hold.get("prior_m", float("nan")),
                               hold.get("n", 0)))
                if self.advance_target in ("handoff", "handoff_lateral"):
                    # D-88: aim at what the servo measured at convergence,
                    # when it agrees with the goal point it converged on
                    p_h, detail = self._handoff_point()
                    if p_h is not None and self.advance_target == "handoff_lateral":
                        # D-93, Eq. (66): only the part ACROSS the tool axis.
                        # The range error of Eq. (65) lies along the ray, and
                        # the ray is the tool axis to within the camera's
                        # mount angle; MEASURED PP20 iteration 1: hand-off
                        # points +3.5 .. +9.2 mm past the fruit along the
                        # axis broke 3 pedicels before the close.
                        p_h, depth_detail = self._lateral_handoff(p_h, aim_xyz, jaw0)
                        detail = "%s; %s" % (detail, depth_detail)
                    standoff = max(0.0, self._servo_param("pregrasp_jaw_dist_m", 0.065))
                    goal = jaw0 + standoff * K.tool_axis(self.q)
                    if p_h is None:
                        self.get_logger().warn("advance_target handoff: %s; aiming at the "
                                               "ranked point" % detail)
                    elif np.linalg.norm(p_h - goal) > self.advance_handoff_gate_m:
                        self.get_logger().warn(
                            "advance_target handoff: hand-off point %s is %.4f m from the goal "
                            "point %s > advance_handoff_gate_m %.3f (%s); aiming at the ranked "
                            "point" % (np.round(p_h, 4), np.linalg.norm(p_h - goal),
                                       np.round(goal, 4), self.advance_handoff_gate_m, detail))
                    else:
                        self.get_logger().info(
                            "ADVANCE_TARGET " + json.dumps(dict(
                                source=self.advance_target, detail=detail,
                                handoff_xyz=np.round(p_h, 4).tolist(),
                                ranked_xyz=np.round(aim_xyz, 4).tolist(),
                                goal_xyz=np.round(goal, 4).tolist(),
                                handoff_minus_ranked_m=round(float(np.linalg.norm(p_h - aim_xyz)), 4),
                                handoff_minus_goal_m=round(float(np.linalg.norm(p_h - goal)), 4))))
                        aim_xyz, aim_from_handoff = p_h, True
                        self._last_target_xyz = np.asarray(p_h, float).copy()
                gap = aim_xyz - jaw0
                gap_norm = float(np.linalg.norm(gap))
                approach = (gap / gap_norm if gap_norm > 1e-9
                            else K.tool_axis(self.q))
                advance = max(0.0, self._servo_param("pregrasp_jaw_dist_m", 0.065))
                advance += float(self.get_parameter("advance_extra_m").value)
                if aim_from_handoff and self.advance_target == "handoff":
                    # the measured gap is the advance, within the gate either
                    # side of the nominal standoff. handoff_lateral keeps the
                    # nominal advance, as ranked does (D-93): only the
                    # direction comes from the hand-off
                    advance = float(np.clip(gap_norm, advance - self.advance_handoff_gate_m,
                                            advance + self.advance_handoff_gate_m))
                advance = min(advance, gap_norm)
                target_pos = jaw0 + advance * approach
                if self._fruit_radius_m is None:
                    self._fruit_radius_m = self._servo_param(
                        "fruit_radius_m", 0.0, node=self.detector_node)
                slow_zone = self._radius_now() + self.approach_slow_zone
                if self.slow_whole_advance:
                    slow_zone = max(slow_zone, advance)
                # OPEN THE JAW BEFORE THE ADVANCE (D-73). Nothing did: the jaw
                # entered every advance at home_pose's 0.030 per finger (54 mm
                # clear span when the pads are 3 mm inboard) against a 56 mm
                # fruit, and the left finger met its surface at 9.13 N
                # (MEASURED run 5, joint gripper = 0.0300 throughout).
                self._send_grip(self.grip_open)
                _gs = getattr(self, "_grip_samples", ())
                grip_now = _gs[-1][1] if len(_gs) else None
                if (self.open_wait_always or grip_now is None
                        or grip_now < self.grip_open - 0.001):
                    self._sleep(self.grip_settle_s)
                else:
                    self.get_logger().info(
                        "jaw already open (finger %.4f m >= %.4f - 0.001): no grip_settle_s wait"
                        % (grip_now, self.grip_open))
                self.get_logger().info(
                    "Advance %.4f m at %.3f m/s, last %.4f m (fruit_radius_m %.4f + "
                    "approach_slow_zone %.3f) at approach_slow_speed %.3f m/s"
                    % (advance, self.advance_speed, slow_zone, self._fruit_radius_m,
                       self.approach_slow_zone, self.approach_slow_speed))
                ok, why = self._move_jaw_to(target_pos, self.advance_speed, follow_line=True,
                                            contact_abort=self.contact_abort_enabled,
                                            slow_zone=slow_zone,
                                            slow_speed=self.approach_slow_speed)
                if not ok and why.startswith("contact_abort"):
                    ok_r, why_r = self._retreat_after_contact(jaw0, approach)
                    self._contact_aborts += 1
                    self._skipped_contact.append(dict(
                        target=self._current_target, name=self._current_target_name,
                        xyz=[float(v) for v in candidate['xyz']],
                        why=why, retreat_ok=ok_r, retreat=why_r))
                    self._publish_fsm_state()
                    self.get_logger().error(
                        "Advance failed: %s; skipped_contact %s; retreat %s (%s)"
                        % (why, self._current_target,
                           "completed" if ok_r else "FAILED", why_r))
                    continue
                if not ok and self.advance_accept_short_m > 0.0:
                    # D-75: a stall with the fruit centre already between the
                    # pads still encloses it. MEASURED run 7 pick 2: "timed out
                    # 0.014 m short" at 0.10 N finger load (no contact); the
                    # pads span jaw_center +/- FINGER_LEN/2 = 15 mm.
                    m = re.match(r"timed out ([0-9.]+) m short", why)
                    if m and float(m.group(1)) <= self.advance_accept_short_m:
                        self.get_logger().warn(
                            "Advance stalled %s m short <= advance_accept_short_m %.3f: "
                            "the fruit centre is between the pads; closing"
                            % (m.group(1), self.advance_accept_short_m))
                        ok = True
                if not ok:
                    self.get_logger().error("Advance failed: %s" % why)
                    continue
                
                # Close gripper
                self._set_stage("close")
                self._close_grip()
                
                # Detach (retreat, or T3.5 bend-and-pull)
                self._last_approach = np.asarray(approach, float)
                self._enter_state(self.State.DETACH)
                jaw1 = K.jaw_position(self.q, self.gripper_len)
                if self.detach_mode == "bend_pull":
                    ok, why = self._bend_pull(jaw1, approach)
                else:
                    ok, why = self._move_jaw_to(jaw1 - self.retreat_m * approach, self.advance_speed)
                if not ok:
                    self.get_logger().error("Detach retreat failed: %s" % why)
                    self._release_after_fail("failed detach retreat")
                    continue
                self._sleep(1.0)
                
                # Verify grasp
                self._enter_state(self.State.VERIFY_GRASP)
                if self.grasp_verify == "sensors":
                    ok_held, why_held = self._sensor_verdict()
                    self._publish_grasp_verdict(ok_held, why_held, "sensors")
                    if not ok_held:
                        self.get_logger().error(
                            "Grasp verification (sensors) failed for target %s: %s"
                            % (self._current_target, why_held))
                        self._release_after_fail("failed sensor verification")
                        continue
                    self.get_logger().info("Grasp verification (sensors) passed for "
                                           "target %s: %s" % (self._current_target, why_held))
                    # Weld whatever fruit is in the jaw (simulator plumbing; the
                    # attach node picks it). best = what it reports holding.
                    self._weld("", True)
                    best = self._welded
                else:
                    before = before_advance if self.grasp_verification_fix else self._fruit_poses()
                    after = self._fruit_poses()
                    moved = {k: float(np.linalg.norm(after[k] - before[k])) for k in before if k in after}
                    jaw_w = K.jaw_position(self.q, self.gripper_len) + self.base_off
                    held = {k: float(np.linalg.norm(after[k] - jaw_w)) for k in moved}
                    cand = [k for k in moved if moved[k] > self.success_move_m and held[k] <= self.grasp_radius_m]
                    best = min(cand, key=held.get) if cand else None
                    self._publish_grasp_verdict(best == self._current_target_name and best is not None,
                                                "legacy: best=%s expected=%s" % (best, self._current_target_name),
                                                "legacy")
                    if best is None or best != self._current_target_name:
                        self.get_logger().error("Grasp verification failed for %s (expected %s, got %s)" %
                                                (self._current_target_name, self._current_target_name, best))
                        self._release_after_fail("failed legacy verification")
                        continue
                    # Weld fruit
                    self._weld(best, True)
                self._picks_succeeded += 1
                
                # Phase 5: Place
                self._enter_state(self.State.QUERY_BUCKET)
                self._query_bucket_pose()
                
                self._enter_state(self.State.PLACE_APPROACH)
                ok, why = self._place_approach_outer_surface()
                if not ok:
                    self.get_logger().error("Place approach failed: %s" % why)
                    self._weld(best, False)
                    continue
                
                self._enter_state(self.State.PLACE_RELEASE)
                was_welded = self._welded is not None
                released = self._weld(best, False)
                if was_welded and not released:
                    self.get_logger().error("Weld release not confirmed")
                self._send_grip(self.grip_open)
                self._sleep(1.0)
                self._confirm_release()
                self._picks_placed += 1
                # D-81: this fast-mode path never marked the placed target
                # completed, so the detector's remembered track at the vacated
                # site ranked first again (MEASURED GUI run 6: pick 2 = target 0
                # = the fruit already in the bucket). Exclude it by id and point.
                done_xyz = (self._last_target_xyz if self._last_target_xyz is not None
                            else np.asarray(candidate['xyz'], float))
                self._completed_xyz.append(np.asarray(done_xyz, float).copy())
                for tid in {candidate.get('id'), self.ap.locked} - {None}:
                    self.ap.completed.add(tid)
                self.get_logger().info(
                    "target %s completed: excluded by id and within "
                    "completed_target_exclusion_m of %s" % (candidate.get('id'),
                                                            np.round(done_xyz, 3)))
                
                # Phase 6: Return to intermediate
                self._enter_state(self.State.RETURN_INTERMEDIATE)
                ok, why = self._return_to_intermediate()
                if not ok:
                    self.get_logger().warn("Intermediate return failed: %s" % why)
                
                # Reset for next pick
                self._current_target = None
                self._current_target_xyz = None
                self._pick_queue = []
                self._pick_queue_idx = 0
                self.ap.detect(self._now())
                break  # Exit pick queue loop, restart search for next cycle
            
            # Record cycle time
            cycle_time = self._now() - self._cycle_start_time
            self._cycle_times.append(cycle_time)
            self._log_state_timing()
        
        # Log summary
        self._log_summary()
        
        if self.legacy_harvest_count:
            if self._picks_succeeded > 0:
                return self._finish("SUCCESS", "picked %d/%d" % (self._picks_succeeded, self._picks_attempted), self._fruit_poses())
            return self._finish("FAIL", "no successful picks", self._fruit_poses())
        placed = self._picks_placed - placed0
        detail = ("placed %d this cycle; run so far: %d grasps verified, %d placed, "
                  "%d attempted" % (placed, self._picks_succeeded, self._picks_placed,
                                    self._picks_attempted))
        return self._finish("SUCCESS" if placed > 0 else "FAIL", detail, self._fruit_poses())

    def _select_next_target(self):
        """Select the next reachable fruit target."""
        reachable = self._reachable_fruit()
        if not reachable:
            return None
        # Select nearest reachable fruit
        best = reachable[0]
        pos = self._fruit_poses()[best] - self.base_off
        self.get_logger().info("SELECTED: %s at base %s" % (best, np.round(pos, 3)))
        return best

    def _blend_trajectory(self, waypoints, vmax=None, accel=None):
        """Plan a trajectory through waypoints with blending (no full stops)."""
        if vmax is None:
            vmax = self.transit_vmax
        if accel is None:
            accel = self.transit_accel
        q_now = np.asarray(self.q, float)[:4]
        full_waypoints = [q_now] + [np.asarray(w, float)[:4] for w in waypoints]
        traj, total_s, _ = K.plan(full_waypoints, vmax=vmax, rate_hz=self.plan_rate_hz)
        report = K.validate(traj, self.gripper_len)
        if report["limit_violations"]:
            return None, 0.0, "blend: planner refused, joint limits (%s)" % report["limit_violations"]
        return traj, total_s, "ok"

    def _execute_blended(self, traj):
        """_stream_trajectory, then (D-91, transit_hold_at_end) one command
        of the measured pose: zero velocity, so the controller does not keep
        the last tick's command while the next stage does something else."""
        ok, why = Sequencer._stream_trajectory(self, traj)
        if getattr(self, "transit_hold_at_end", False) and rclpy.ok() and self.q is not None:
            self._send_q(np.asarray(self.q, float)[:4])
        return ok, why

    def _stream_trajectory(self, traj):
        """Execute a blended trajectory without stopping at waypoints, then
        CHECK THAT THE ARM ARRIVED.

        Streaming the setpoints is not arriving at them. MEASURED
        (T3/S38_place_seed2): the transit and the drop descent both reported
        success with shoulder_y pinned at its limit, and the fruit was released
        0.22 m from the drop point. The last setpoint is held for up to
        transit_settle_s; the leg fails if any joint is still further than
        transit_arrive_tol_rad from it."""
        for qq in traj:
            if not rclpy.ok():
                return False, "shutdown"
            q_new, ok, why = V.safe_step(self.q, np.asarray(qq, float)[:4]
                                         - np.asarray(self.q, float)[:4],
                                         self.transit_vmax / self.plan_rate_hz)
            if not ok:
                return False, why
            self._send_q(np.asarray(qq, float))
            self._record_executed()
            self._tick(self.plan_rate_hz)
        if not len(traj):
            return True, "ok"
        goal = np.asarray(traj[-1], float)[:4]
        t0 = self._now()
        while rclpy.ok():
            err = np.abs(np.asarray(self.q, float)[:4] - goal)
            if float(err.max()) <= self.transit_arrive_tol_rad:
                return True, "ok"
            if self._now() - t0 > self.transit_settle_s:
                j = int(np.argmax(err))
                return False, ("arrived %.3f rad off on %s (tol %.3f rad) after %.1f s settle"
                               % (err[j], V.JOINT_ORDER[j], self.transit_arrive_tol_rad,
                                  self.transit_settle_s))
            self._send_q(goal)
            self._record_executed()
            self._tick(self.plan_rate_hz)
        return False, "shutdown"

    # ================================================================
    # REFACTORED _cycle WITH STATE MACHINE (Phase 5)
    # ================================================================
    def _cycle_fast(self):
        """Fast pick-and-place cycle using state machine."""
        if not rclpy.ok():
            return False

        self._cycle_start_time = self._now()
        self._state_times = {}
        self._state_start_time = self._now()

        before = self._fruit_poses()
        if len(before) <= 6:
            self.get_logger().info(
                "sequencer[%s]: fruit at start: %s"
                % (self.method,
                   {k: np.round(v, 3).tolist() for k, v in before.items()}))
        else:
            self.get_logger().info(
                "sequencer[%s]: %d fruit in the scene, %d reachable"
                % (self.method, len(before), len(self._reachable_fruit())))

        # SCAN -> SELECT
        self._enter_state(self.State.SCAN)
        target = self._select_next_target()
        if target is None:
            return self._finish("FAIL", "no reachable fruit", before)

        self._enter_state(self.State.SELECT)
        self._last_target_xyz = self._fruit_poses()[target] - self.base_off

        # APPROACH (IBVS servo)
        self._enter_state(self.State.APPROACH)
        t0 = self._now()
        ok, why = self._perceive_and_approach()
        if not ok:
            return self._finish("FAIL", why, before)
        servo_s = self._now() - t0

        # GRASP
        self._enter_state(self.State.GRASP)
        jaw0 = K.jaw_position(self.q, self.gripper_len)
        approach = K.tool_axis(self.q)
        advance = max(0.0, self._servo_param("pregrasp_jaw_dist_m", 0.065))
        advance += float(self.get_parameter("advance_extra_m").value)
        target_pos = jaw0 + advance * approach
        ok, why = self._move_jaw_to(target_pos, self.advance_speed, follow_line=True)
        if not ok:
            return self._finish("FAIL", "advance failed: %s" % why, before)

        # Verify grasp position
        jaw_now = K.jaw_position(self.q, self.gripper_len)
        approach_now = K.tool_axis(self.q)
        nearest = None
        for name, pos in sorted(self._fruit_poses().items()):
            dvec = (pos - self.base_off) - jaw_now
            d = float(np.linalg.norm(dvec))
            along = float(np.dot(dvec, approach_now))
            lateral = float(np.linalg.norm(dvec - along * approach_now))
            if d < 0.20:
                if nearest is None or d < nearest[1]:
                    nearest = (name, d, along, lateral)
        detail = ""
        if nearest is not None:
            detail = ("nearest=%s d=%.4f along=%+.4f lateral=%.4f"
                      % (nearest[0], nearest[1], nearest[2], nearest[3]))
        self._set_stage("close", detail)
        self._send_grip(self.grip_closed)
        self._sleep(self.grip_settle_s)

        # DETACH (retreat + abscission)
        self._enter_state(self.State.DETACH)
        jaw1 = K.jaw_position(self.q, self.gripper_len)
        ok, why = self._move_jaw_to(jaw1 - self.retreat_m * approach,
                                    self.advance_speed)
        if not ok:
            return self._finish("FAIL", "detach retreat failed: %s" % why, before)
        self._sleep(1.0)

        # Verify grasp
        after = self._fruit_poses()
        moved = {k: float(np.linalg.norm(after[k] - before[k]))
                 for k in before if k in after}
        jaw_w = K.jaw_position(self.q, self.gripper_len) + self.base_off
        held = {k: float(np.linalg.norm(after[k] - jaw_w)) for k in moved}
        cand = [k for k in moved
                if moved[k] > self.success_move_m and held[k] <= self.grasp_radius_m]
        best = min(cand, key=held.get) if cand else None
        grasped = best is not None
        if not grasped:
            if not grasped and moved:
                far = max(moved, key=moved.get)
                self.get_logger().info(
                    "  grasp test: no fruit both moved > %.3f m AND stayed within "
                    "%.3f m of the jaw. Furthest-moved was %s at %.3f m displaced "
                    "but %.3f m from the jaw%s."
                    % (self.success_move_m, self.grasp_radius_m, far, moved[far],
                       held[far],
                       " - it left on its own, it was not carried"
                       if held[far] > self.grasp_radius_m else ""))
            why = "no fruit carried" if not moved else "fruit knocked off"
            return self._finish("FAIL", why, before, moved)

        # WELD the fruit
        self._weld(best, True)

        # TRANSPORT (carry to bucket) - START PARALLEL PERCEPTION HERE
        self._enter_state(self.State.TRANSPORT)
        self._transport_start_time = self._now()

        # Pre-select next target DURING transport (parallel perception)
        if self.parallel_perception:
            self._next_target = self._select_next_target()

        self.pub_target.publish(self._point(after[best] - self.base_off))

        # Lift clear of truss (blended with transport)
        self._enter_state(self.State.TRANSPORT)  # sub-stage: lift
        jaw2 = K.jaw_position(self.q, self.gripper_len)
        lift_pos = jaw2 + np.array([0.0, 0.0, self.lift_m])
        ok, why = self._move_jaw_to(lift_pos, self.advance_speed)
        if not ok:
            return self._finish("FAIL", "lift failed: %s" % why, before, moved)

        # Plan carry to bucket
        self._enter_state(self.State.TRANSPORT)  # sub-stage: plan
        q_place, info = K.ik_best_pitch(tuple(self.place_xyz), self.gripper_len)
        if q_place is None:
            return self._finish("FAIL", "place pose unreachable: %s"
                                % info.get("reason", "?"), before, moved)

        # Blended trajectory: lift -> place (no full stop)
        waypoints = [lift_pos, self.place_xyz]
        traj, total_s, why = self._blend_trajectory(waypoints)
        if traj is None:
            return self._finish("FAIL", why, before, moved)

        self._publish_plan(traj)
        self.get_logger().info(
            "blended carry: %d points, %.2f s, tool pitch %.1f deg"
            % (len(traj), total_s, info.get("pitch_deg", float("nan"))))

        self._enter_state(self.State.TRANSPORT)  # sub-stage: carry
        ok, why = self._execute_blended(traj)
        if not ok:
            return self._finish("FAIL", "carry failed: %s" % why, before, moved)

        # RELEASE
        self._enter_state(self.State.RELEASE)
        was_welded = self._welded is not None
        released = self._weld(best, False)
        if was_welded and not released:
            return self._finish("FAIL", "carry weld release not confirmed", before, moved)
        self._send_grip(self.grip_open)
        self._sleep(1.0)  # reduced from 2.0

        # RETURN - go to next target or home
        self._enter_state(self.State.RETURN)
        transport_time = self._now() - self._transport_start_time
        self.get_logger().info("Transport completed in %.2fs" % transport_time)

        if self.return_near_next and self._next_target is not None:
            # Return to near next target (pre-position for next cycle)
            next_pos = self._fruit_poses()[self._next_target] - self.base_off
            q_ret, info = K.ik_best_pitch(tuple(next_pos), self.gripper_len)
            if q_ret is not None:
                self.get_logger().info("Returning near next target: %s" % self._next_target)
                traj, _, _ = K.plan([np.asarray(self.q, float)[:4], q_ret],
                                     vmax=self.transit_vmax, rate_hz=self.plan_rate_hz)
                self._execute_blended(traj)
            else:
                self._return_observation()
        else:
            self._return_observation()

        # Verify placement
        placed = self._fruit_poses()
        drop = self.place_xyz + self.base_off
        err = (float(np.linalg.norm((placed[best] - drop)[:2]))
               if best in placed else float("nan"))
        # D-81: without ground truth (detector mode: _fruit_poses is empty)
        # the GT test can never pass, so a placed fruit was never marked
        # completed and its target point never excluded; the detector's
        # remembered track at the now-empty site was picked again (MEASURED
        # GUI run 4, pick 3 -> fruit_02's old point). With no GT, the sensor-
        # verified, released carry counts as completed.
        no_gt = not placed
        if (err == err and err < self.place_tol_m) or no_gt:
            if self._last_target_xyz is not None:
                self._completed_xyz.append(self._last_target_xyz.copy())
            self.ap.released()
            if not self._return_observation():
                return self._finish("FAIL", "placed, but safe return failed: " + self.ap.failure,
                                    before, moved)
            self.ap.detect(self._now())
            self._log_state_timing()
            return self._finish(
                "SUCCESS",
                "picked %s and placed it %.3f m from the drop point "
                "(servo %.1fs, transport %.2fs)"
                % (best, err, servo_s, transport_time),
                before, {k: float(np.linalg.norm(placed[k] - before[k]))
                         for k in before if k in placed})
        return self._finish(
            "FAIL",
            "grasped %s but it ended %.3f m from the drop point (tol %.3f)"
            % (best, err, self.place_tol_m), before,
            {k: float(np.linalg.norm(placed[k] - before[k]))
             for k in before if k in placed})


def main(args=None):
    RT.init(args)
    node = Sequencer()
    # MultiThreaded, and it is REQUIRED, not an optimisation: run() blocks for
    # the whole sequence while waiting on messages that arrive on this
    # executor. A SingleThreadedExecutor would deliver nothing while run() was
    # blocked, so the first `while not self.converged` would never terminate.
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)

    if node.get_parameter("auto_start").value:
        threading.Thread(target=node._run_guarded, daemon=True).start()
    try:
        RT.spin_executor(executor)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
