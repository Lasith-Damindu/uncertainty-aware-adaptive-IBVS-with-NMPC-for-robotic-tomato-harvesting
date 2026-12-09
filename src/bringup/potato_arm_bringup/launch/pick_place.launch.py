"""THE WHOLE DEMONSTRATION IN ONE COMMAND.

Scene, biological plant, crop, arm, detection, visual servoing, grasp, pull-off,
carry and place -- shown in Gazebo AND RViz, with every state element recorded.

    ros2 launch potato_arm_bringup pick_place.launch.py

and that is all. Defaults are chosen so the bare command produces the full run
with both viewers open. Common variants:

    ros2 launch potato_arm_bringup pick_place.launch.py gui:=false
    ros2 launch potato_arm_bringup pick_place.launch.py rviz:=false
    ros2 launch potato_arm_bringup pick_place.launch.py method:=pbvs
    ros2 launch potato_arm_bringup pick_place.launch.py record:=false
    ros2 launch potato_arm_bringup pick_place.launch.py scene:=bench
    ros2 launch potato_arm_bringup pick_place.launch.py harvest_all:=true

THE GREENHOUSE WORLD SHOWS 6 FRUIT BY DEFAULT, NOT ITS WHOLE CROP, AND THAT IS
`crop:=harvest` DOING ITS JOB. `crop` picks a FRUIT COUNT, not a scene; it is
independent of `world`, and its default (harvest, 6 fruit) is chosen for grasp
throughput regardless of which plant is under it. `tomato_plant_aoc`'s own
anchor table (D-46, D-47) carries far more fruit than that -- MEASURED
2026-09-14: 112 anchors (12 truss-derived + 100 freestanding single fruit),
against `fruit_field`'s `num_fruit` default of 6 inherited from `crop:=harvest`.
Running

    ros2 launch potato_arm_bringup pick_place.launch.py scene:=bio world:=greenhouse_harvest.world harvest_all:=true

therefore hangs 6 fruit, chosen from whichever 112 anchors sort first with
nothing inside the sequencer's reach shell to prefer -- which reads as "the
100 single fruit are not there" when in fact 106 of the 112 anchors were never
requested. This is not a build or install defect (see D-48): it is `crop`
answering the question it was asked. To see the whole density-reference crop,
name it:

    ros2 launch potato_arm_bringup pick_place.launch.py scene:=bio world:=greenhouse_harvest.world crop:=density harvest_all:=true
    ros2 launch potato_arm_bringup pick_place.launch.py scene:=bio wworld:=greenhouse_harvest.world arm:=potato_arm method:=hybrid harvest_all:=true max_picks:=4 crop:=density reach_bias:=0.7 placement_objective:=outer_surface singularity_recovery_enabled:=true singularity_recovery_gain:=0.5 singularity_recovery_max_step:=0.02 target_stationary_px_s:=2.0 verify_distance_m:=0.05 gui:=true rviz:=true
    ros2 launch potato_arm_bringup pick_place.launch.py scene:=bio world:=harvest_bench.world arm:=potato_arm method:=hybrid harvest_all:=true max_picks:=4 crop:=harvest reach_bias:=0.7 placement_objective:=outer_surface singularity_recovery_enabled:=true singularity_recovery_gain:=0.5 singularity_recovery_max_step:=0.02 target_stationary_px_s:=2.0 verify_distance_m:=0.05 gui:=true rviz:=true

`crop:=density` requests every anchor the resolved world's own table declares
-- DERIVED at launch time from that table's length, not a number copied here
that would go stale the next time `make_aoc_plant.py` regenerates it. See D-48.

CROP:=DENSITY ON THIS WORLD IS KNOWN TO STALL PHYSICS ON THIS HARDWARE (D-49).
MEASURED: with 100 fruit spawned on top of `tomato_plant_aoc`'s own 112-anchor
scaffold, `/clock` produced zero messages in an 8 s sample taken 144+ s after
Gazebo started -- not slow, stalled -- and no `controller_manager` service
timeout, however large, fixes that, because those services are served from
inside the physics step callback. `crop:=harvest` was briefly defaulted to
100 fruit for exactly this reason and reverted (D-49); `crop:=density` is
left available because verifying a crop was actually generated is still
useful, but treat it as a diagnostic tool, not a configuration to run a
pipeline against, until this is re-measured with a lighter contact/collision
setup or a smaller crop.

NOTE: the 72+ anchor physics stall (D-49) was not investigated further; 40
anchors (harvest) is the standard simulation configuration.

WHY THIS IS ONE FILE AND NOT TWO TERMINALS. bringup + servo is the layering the
workspace was built on and it stays supported -- it is what a sweep drives, and
it exists so the pipeline can be restarted against a live world. But that split
makes the pipeline look like two unrelated things. For actually SEEING the
system work, one command is right.

THE ONE ORDERING CONSTRAINT, and it is the same one it always was: the pipeline
must not start until the controllers are running, the arm has been driven to
its home pose, and the crop has been hung on the plant. Otherwise the servo's
first tick reads an all-zeros pose and commands a swing across the workspace --
straight through the truss. Two arguments cover it and they measure DIFFERENT
CLOCKS: `pipeline_delay_s` is WALL seconds waiting for Fortress to load (on a
Jetson the controller spawner needs the best part of a minute against a
127-link plant), and `settle_s` is SIM seconds letting the scene settle once it
is up. See the argument table.

WHAT CHANGED FROM THE ROS 1 pick_place.launch
=============================================
* THE PLANT IS BIOLOGICAL BY DEFAULT. ROS 1 defaulted to `scene:=grasp`, the
  hand-built tomato_grasp.world with three 40 mm spheres floating with gravity
  disabled. The default here is the 127-link scaffold generated from measured
  tissue moduli, with an independent detachable fruit on each anchor.
  `scene:=bench` gets the old toy-target world back.
* THE FRUIT IS REALLY ATTACHED. There is no `reset_fruit` block any more and
  no `fruit_nominal` table. ROS 1 needed both because its fruit were free
  bodies that the arm knocked around while the controllers were coming up, so
  every run started against a scene it had not set up. Here the fruit hang from
  real DetachableJoints, so a sweep of the arm displaces them elastically and
  they spring back -- there is nothing to teleport. What replaced the reset is
  `home_pose_node`, which drives the arm to home BEFORE the crop is disturbed.
* THERE IS NO tuning_gui / debug_gui.launch. It wrapped dynamic_reconfigure,
  which ROS 2 does not have. `rqt_reconfigure` talks to node parameters
  directly and needs no launch file of ours (ROS2_PORT.md M-11).
* `required="true"` HAS NO ROS 2 EQUIVALENT and none is faked. In ROS 1 the
  sequencer was marked required in the two-terminal workflow so its exit tore
  the pipeline down; here it calls rclpy.shutdown() on itself when
  `shutdown_when_done` is set, and this file leaves that OFF -- exactly as the
  ROS 1 pick_place.launch did, and for the same reason: that exit would take
  Gazebo, RViz and the recorder down the instant the run finished, leaving
  nothing to look at.
"""
import os
import math

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction, EmitEvent)
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ua_ibvs_sim.startup_launch import after_controllers_ready

# THE MOUNTING HEIGHT AND THE ARM/SCENE COMPATIBILITY RULES LIVE IN ONE PLACE.
# This file used to re-derive `base_z_world` from `scene` with its own copy of
# the expression, and so did ua_ibvs_sim's bringup.launch.py. The two agreed
# only for arm:=potato_arm; see scene_geometry's header for the metre-sized
# disagreement that hid in the other branch.
from ua_ibvs_sim import gemini305 as G305
from ua_ibvs_sim import scene_geometry as SG
from ua_ibvs_sim.abscission_events import EVENTS_TOPIC as ABSC_EVENTS_TOPIC

#: Where the fruit is released, in base_link. Reachability is a hard constraint
#: on this arm, not a preference: max jaw reach is L1+L2+gripper_len = 0.392 m
#: and the comfortable envelope is a shell at radius 0.24..0.32. This swings
#: base_z round to -65 deg at radius 0.29, clear of the plant row and inside
#: the envelope.
#:
#: IT MUST AGREE WITH THE CRATE'S POSE IN worlds/harvest_bench.world, which
#: places the crate at world (0.1226, -0.2628, 0). base_link sits base_z_world
#: up the pedestal, so the two are the same point. Change one and the other
#: must follow, or every successful pick is scored as a placement failure.
PLACE_XYZ = [0.1226, -0.2628, 0.020]


#: crop -> how many fruit to hang. Two FIXED configurations of one plant; see
#: the `crop` argument's comment and D-38 for the measurement behind the
#: split. A third crop, "density", is NOT in this dict on purpose -- see
#: `_num_fruit` and D-48: its count is DERIVED from the resolved scene's own
#: anchor table at launch time, because a fixed number here would go stale
#: exactly the way D-46/D-47 already found other transcribed counts stale.
#:
#: harvest WAS 100 FOR ONE SESSION, AND IT STALLED THE SIM (D-49). On
#: greenhouse_harvest.world, tomato_plant_aoc's own pedicel scaffold is
#: already 112 anchors (~448+ joints, D-46/D-47) before any fruit spawn;
#: adding 100 independently-spawned fruit models on top of that, each with
#: its own collision and DetachableJoint, MEASURED as `/clock` not advancing
#: at all in an 8 s sample taken 144+ s after Gazebo started -- not slow,
#: stalled. Controller activation completes in gz_ros2_control's update
#: loop even though ROS services have a separate executor, so no controller-manager or
#: switch timeout, however large, fixes a physics loop that is not stepping.
#: Back to 6: `crop:=density` (below) is the deliberately-opt-in path to the
#: full crop, exactly so `harvest` stays the FAST configuration D-38 built it
#: to be. See D-49.
CROP_NUM_FRUIT = {"harvest": 28, "perception": 24}

#: crop -> reach_bias. THE HARVEST CROP WAS STARVED OF REACHABLE FRUIT.
#: fruit_field computes k = min(len(near), round(bias * n)), so at the previous
#: flat 0.2 the harvest crop got round(0.2*6) = 1 reachable anchor and five
#: distractors, while perception got round(0.2*24) = 5, capped to all 4. The
#: fast configuration -- the one that exists to grasp -- was the one with
#: almost nothing to grasp, which capped an episode at a single attempt.
#: 0.7 gives round(0.7*6) = 4, i.e. every reachable anchor plus two
#: distractors. Perception keeps 0.2 so its frame stays full of clutter.
#: "density" uses 0.0 -- it asks for every anchor the table has, so there is
#: no "distractor" fraction left to bias; see `_num_fruit`.
CROP_REACH_BIAS = {"harvest": 0.7, "perception": 0.2, "density": 0.0}



def _bio_fruit_radius(sim_pkg, default=0.0193):
    """Fruit radius for the bio scene, from the anchor table's derived `meta`.

    Falls back to the pre-D-43 literal ONLY if the table predates the meta
    block, and says so, because a silently stale radius mis-sizes every blob
    the detector accepts and every depth it infers from apparent size.
    """
    import yaml
    for name in ("fruit_anchors_aoc.yaml", "fruit_anchors.yaml"):
        path = os.path.join(sim_pkg, "config", name)
        try:
            with open(path) as fh:
                meta = (yaml.safe_load(fh) or {}).get("meta") or {}
            r = meta.get("fruit_radius_m")
            if r:
                return float(r)
        except Exception:
            continue
    print("[pick_place] WARNING: no `meta.fruit_radius_m` in any anchor table; "
          "falling back to the pre-D-43 literal %.4f m, which is the COCKTAIL "
          "value and is wrong for any other cultivar. Re-run "
          "scripts/derive_pedicel_meta.py." % default)
    return default


def _scene_anchors_path(sim_pkg, world_path):
    """Which anchor table the RESOLVED world actually loads -- same rule
    `bringup.launch.py` uses to pick the plant/anchors pair (D-41), repeated
    here because `crop:=density` needs the table's own length, not its
    contents. `world_path` is `_world_path`'s output: "" means "let `scene`
    choose", which for `scene:=bio` is `harvest_bench.world` / the parent
    `fruit_anchors.yaml`, not the greenhouse subset.
    """
    greenhouse = os.path.basename(world_path or "") == "greenhouse_harvest.world"
    name = "fruit_anchors_aoc.yaml" if greenhouse else "fruit_anchors.yaml"
    return os.path.join(sim_pkg, "config", name)


def _density_count(sim_pkg, world_path):
    """Every anchor the resolved scene's own table declares. DERIVED at
    launch time, not written down here -- D-48, and the same lesson D-46/D-47
    already learned about `make_aoc_plant.py`'s own counts: a number copied
    out of a generator's output is correct when written and silently stale
    the next time that generator runs.
    """
    import yaml
    path = _scene_anchors_path(sim_pkg, world_path)
    with open(path) as fh:
        n = len(yaml.safe_load(fh)["fruit_anchors"])
    if n <= 0:
        raise RuntimeError("crop:=density: %s declares no anchors" % path)
    return n


def _num_fruit(crop, override, sim_pkg=None, world_path=None):
    """Resolve `crop` to a fruit count, unless `num_fruit` overrides it.

    Raises on an unknown crop rather than defaulting: harvest and perception
    differ by 2x in RTF and by 50x in measured association-failure rate
    (D-38), and density is UNMEASURED for RTF (see its own argument comment)
    -- silently running the wrong one would not fail, it would quietly answer
    a different question.
    """
    # RETURNS A STRING. Everything in launch_arguments is substituted as text;
    # handing back an int raises "'int' object is not iterable" from deep
    # inside launch, with no mention of which argument caused it.
    if str(override).strip():
        return str(int(override))
    if crop == "density":
        return str(_density_count(sim_pkg, world_path))
    if crop not in CROP_NUM_FRUIT:
        raise RuntimeError(
            "crop:=%r is not one of %s. Refusing to guess: harvest and "
            "perception differ by 2x in RTF and by 50x in measured "
            "association-failure rate, and density is a different crop size "
            "again."
            % (crop, ", ".join(sorted(set(CROP_NUM_FRUIT) | {"density"}))))
    return str(CROP_NUM_FRUIT[crop])


def _reach_bias(crop, override):
    """Resolve `crop` to a reach_bias unless the argument overrides it."""
    if str(override).strip():
        return str(float(override))
    if crop not in CROP_REACH_BIAS:
        raise RuntimeError("crop:=%r is not one of %s."
                           % (crop, ", ".join(sorted(CROP_REACH_BIAS))))
    return str(CROP_REACH_BIAS[crop])


def _world_path(w):
    """Resolve a bare world filename against ua_ibvs_sim/worlds.

    Empty stays empty: bringup.launch.py reads that as "let `scene` choose",
    which is the default path and must not change. A value containing a
    separator is taken as an explicit path and passed through untouched.
    """
    if not w:
        return ""
    if os.sep in w:
        return w
    return os.path.join(
        get_package_share_directory("ua_ibvs_sim"), "worlds", w)

def _injected(sim_pkg_section):
    import yaml as _y
    path = os.path.join(get_package_share_directory("ua_ibvs_sim"), "config",
                        "injected_errors.yaml")
    return _y.safe_load(open(path))[sim_pkg_section]


def _hand_eye(arg):
    """readiness T4.3: (xyz, rpy) xacro strings, drawn from `seed` when on."""
    if arg("hand_eye_error").lower() not in ("1", "true"):
        return "0 0 0", "0 0 0"
    from ua_ibvs_sim import injected_errors as IE
    c = _injected("hand_eye")
    return IE.hand_eye_error(int(arg("seed")), float(c["xyz_m"]), float(c["rpy_rad"]))


def _rigid_carry(arg):
    """readiness T4.1: carry_mode:=friction turns the weld off; weld keeps
    rigid_carry as given (true by default)."""
    mode = arg("carry_mode")
    if mode not in ("weld", "friction"):
        raise ValueError("carry_mode:=%s is not weld | friction" % mode)
    return "false" if mode == "friction" else arg("rigid_carry")


ARGS = (
    ("headless_rendering", "false",
     "readiness T5.3: Gazebo renders the cameras through EGL on the GPU (no X "
     "display); false = through $DISPLAY, as before"),
    ("perception_depth", "32FC1",
     "readiness T4.4 camera parity: the depth encoding perception consumes. "
     "32FC1 = metres, as before; 16UC1 = millimetres (0 = no measurement), what "
     "the Orbbec ROS 2 driver publishes -- read from depth_perturb's "
     "/gemini305/depth/image_mm, so the driver's path is exercised in sim"),
    ("hand_eye_error", "false",
     "readiness T4.3: render the camera off its URDF mount by a hand-eye "
     "calibration error drawn from `seed` (ua_ibvs_sim config/injected_errors.yaml: "
     "+-3 mm, +-2 deg per axis); false = exact"),
    ("image_latency", "false",
     "readiness T4.3: perception gets colour and depth through image_delay_relay -- "
     "per-frame delay U[0, 150] ms and 5 % frame drops, seeded, stamps kept"),
    ("actuator_errors", "false",
     "readiness T4.3: arm commands pass a per-joint first-order lag and backlash "
     "(actuator_lag, seeded) between arm_cmd_arbiter and the controller; needs "
     "cmd_arbiter:=true"),
    ("disturbances", "false",
     "readiness T4.2: start ua_ibvs_sim harvest_disturbances -- seeded OU wind "
     "(drag from air speed), leaf occlusion events and illumination events "
     "(config/harvest_disturbances.yaml, every draw from `seed`); false = the "
     "nominal condition, none"),
    ("carry_mode", "weld",
     "readiness T4.1: weld = the picked fruit is welded to the jaw for the "
     "transfer (rigid_carry); friction = no weld, the grip alone carries it, and "
     "grasp_scorer reports slip and minimum pad force over the carry"),
    ("weld_publisher", "persistent",
     "D-106: weld commands (fruit_field startup detach, grasp_attach attach/"
     "release) through one persistent gz-transport publisher per topic, sent "
     "only once connected; cli = one `ign topic -p` run per request (D-105: "
     "1.9 s each, 52-53 % lost)"),
    ("confirm_attach", "true",
     "D-102: grasp_attach confirms each attach from the weld plugin's state "
     "(READY -> request -> ACK `attached`, gated on the fruit being in the "
     "jaw); false = the blind attach of D-95"),
    ("track_weld_state", "true",
     "D-100: grasp_attach records the weld plugin's own state on /grasp/track "
     "(an `ign topic -e` watch per fruit); false records poses only (A/B of "
     "D-99's stuck-weld cause)"),
    ("rigid_carry", "true",
     "weld a picked fruit to the jaw for the transfer so it cannot slide out "
     "under acceleration; false reproduces D-40's friction-only carry. The "
     "weld engages only after close and abscission succeed, so grasp-time "
     "selectivity is measured either way. See D-42"),
    ("active_search_enabled", "true", "bounded local/global search and target reacquisition"),
    ("active_search_config", "", "ROS parameter YAML; empty uses visual_servo_control/config/active_search.yaml"),
    ("scene", "bio", "bio = the biological plant (DEFAULT); bench = the old "
                     "3x tomato_plant toy-target world"),
    # Base mode: fixed (original) or mobile (holonomic plate). Default fixed
    # to preserve identical behaviour of existing configuration.
    ("base", "fixed", "fixed | mobile -- fixed = weld base_mount to world (original); mobile = holonomic plate carries arm + bucket"),
    # potato_arm ONLY, and `ros2 launch ... --show-args` must say so. This read
    # "potato_arm (DEFAULT) | generic6r" while the stand-in had no gripper, no
    # IK and no mounting height here -- so the help text was the reason someone
    # would try a combination that then hung silently. The stand-in is still
    # first-class in ua_ibvs_sim's own bringup/benchmark launches.
    ("arm", "potato_arm",
     "potato_arm ONLY. The generic6r stand-in cannot run this pipeline "
     "(no gripper, no IK for its joints, no mounting height) -- launching it "
     "raises with the detail. Use ua_ibvs_sim/bringup.launch.py for that arm."),
    ("gui", "true", "Gazebo client window"),
    # PASSED STRAIGHT THROUGH to ua_ibvs_sim/bringup.launch.py, which already
    # declares it as "world file; empty = the one `scene` selects". Exposed
    # here so the greenhouse world is reachable from the one-command demo
    # without inventing a fourth `scene`.
    #
    # IT IS A WORLD OVERRIDE, AND IT CHANGES THE PLANT. This comment used to say
    # greenhouse_harvest.world "grows the same model://single_plant at the same
    # baked pose", which was true before D-41 and false after it: that world
    # grows model://tomato_plant_aoc and loads config/fruit_anchors_aoc.yaml, a
    # subset of fruit_anchors.yaml (size not written here -- see D-44's own
    # lesson about transcribed counts; `make_aoc_plant.py` derives and prints
    # it every run). The root pose, anchor ids and offsets are shared, so
    # base_z_world stays correct -- but the reach shell does NOT: D-46 derives
    # each anchor's `pj1` pose from this body's own mesh rather than copying
    # single_plant's, which moves every anchor, so the sequencer's reach
    # numbers on this scene differ from single_plant's and must be read from
    # `make_aoc_plant.py`'s own `REACH` line, not assumed. The BODY, the
    # canopy and therefore every detection and occlusion number also differ.
    #
    #     scene:=bio                                 -> single_plant     (DEFAULT)
    #     scene:=bio world:=greenhouse_harvest.world -> tomato_plant_aoc
    #
    # The aoc plant was a PERCEPTION-REALISM scene ONLY through D-45: D-44
    # measured its pedicel roots sitting 15.5 .. 109.7 mm from any woody or
    # truss surface, because its anchors were copied from a plant it is not,
    # and `ros2 run ua_ibvs_sim check_anchor_attachment` failed it
    # deliberately. D-46 fixed that by deriving the `pj1` pose from this
    # body's own Branch1.dae instead of copying single_plant's, and D-47 grew
    # its crop to 112 anchors; the check now PASSes at 0.01 mm, but the
    # reach-shell calibration for this body is still unmeasured (D-46 sec. 5),
    # so a controller result taken here should say so.
    ("world", "", "world file (bare name or path); empty = the one `scene` "
                  "selects. worlds/greenhouse_harvest.world swaps the bio "
                  "plant for model://tomato_plant_aoc -- its anchors are on "
                  "its branches per D-46/D-47, but its reach-shell "
                  "calibration is still unmeasured"),
    ("rviz", "true", "RViz on the pipeline topics"),
    ("method", "hybrid", "ibvs | pbvs | hybrid"),
    ("record", "true", "write the run workbook"),
    ("place", "true", "carry and place after the grasp"),
    ("harvest_all", "true", "return to observation after place; stop after bounded search or max_picks"),
    ("max_picks", "4", "maximum number of pick attempts in a harvest run"),
    ("target_source", "detector", "detector = use tomato_detector (default); oracle = use simulator ground truth fruit poses"),
    ("pick_diagnostics", "false", "log source geometry, settling, servo errors and exact approach exits"),
    ("grasp_verification_fix", "false", "score the selected simulator fruit using snapshots before advance and after retreat"),
    ("legacy_harvest_count", "false",
     "true = the former cycle result: SUCCESS whenever the run had ever "
     "verified a grasp, counted before the place (defect #20: logged '4 "
     "picked, 0 failed' for one grasp whose place failed); false = a cycle "
     "succeeds only if it placed a fruit"),
    ("grasp_verify", "sensors",
     "sensors = the sequencer verifies a grasp from finger position and pad "
     "forces only (readiness T1.1); legacy = the former in-loop ground-truth "
     "check, unchanged, for ablations"),
    ("grasp_wrist_gate", "false",
     "readiness T3.8: also require the wrist load cell's added load (median |F| "
     "after the retreat minus before the close) >= half the cultivar fruit "
     "weight; false = logged in every verdict, not gating"),
    ("grasp_gap_gate", "false",
     "sensors mode: also require the finger gap (grasp_check gap_min); false = "
     "both pads >= half the effort limit only (user decision 2026-10-29)"),
    ("legacy_bucket_tf_duplicate", "false",
     "true = also start pick_place's own bucket_tf_publisher, as before; the "
     "sim bring-up already starts one, so this ran two nodes under one name "
     "(defect #6, readiness T1.5)"),
    ("target_retention", "false",
     "readiness T3.6: the servo holds a briefly unseen target on its prediction "
     "(max age sqrt(2 pixel_tol / kf_accel) = 0.17 s), and after a target loss "
     "the sequencer backs out and tries ONE viewpoint change (the target's scan "
     "viewpoint) before abandoning; false = abandon on the first loss, as before"),
    ("legacy_place_path", "false",
     "true = the former place approach, a straight jaw line from the fruit to "
     "above the bucket (defect #19: drove through the canopy, stalled at the "
     "joint effort limits, knocked fruit off); false = back out along the "
     "approach to in front of every pickable fruit, then a joint-space transit"),
    ("detach_mode", "straight",
     "readiness T3.5 (H4): straight = retreat along the approach axis, as "
     "before; bend_pull = retreat bend_pull_retreat_m, then turn the fruit "
     "sideways about the estimated abscission zone by M_lim/k_knuckle (31.8 deg) "
     "and hold; pair with pedicel_twist:=true"),
    ("retreat_m", "", "straight detach retreat, m; empty keeps the sequencer's "
                      "own default (E4 sweeps 0.065/0.10/0.15)"),
    ("bend_pull_retreat_m", "", "bend_pull retreat before the bend, m; empty keeps 0.065 (H4)"),
    ("bend_pull_side", "", "bend_pull direction about the tool axis, +1/-1; empty keeps +1"),
    ("pedicel_twist", "false",
     "readiness T3.5: twist spring on every pedicel (ua_ibvs_sim bringup); "
     "use with detach_mode:=bend_pull, whose sideways bend twists the fruit "
     "4-5 deg; false = the plant as before"),
    ("grip_force_max_n", "5.0",
     "finger actuator effort limit, N: the fingers keep pressing toward the "
     "closed command and the actuator caps the force (readiness T2.4, user "
     "decision 2026-10-29); 6.0 = the former limit (peaks 6.2-6.5 N measured)"),
    ("cmd_watchdog", "true",
     "arm_cmd_arbiter zeroes every command while the colour images or "
     "/joint_states are older than search_data_max_age_s (0.6 s) (readiness "
     "T2.3); needs cmd_arbiter:=true"),
    ("gain_mode", "live",
     "H3 (readiness T3.4): live = the servo's own adaptive gain, as before; "
     "replaced = the uncertainty node's scheduled gain (report eq. 10) "
     "replaces it; gated = report eq. (21), multiplied by lambda_unc/lambda_max "
     "only on frames whose innovation chi2 > 9.21. replaced/gated start "
     "uncertainty_node"),
    ("uncertainty_node", "false",
     "start ua_ibvs_perception's uncertainty_node (observation only) even "
     "under gain_mode:=live, to record its gain"),
    ("feedforward", "false",
     "H2 (readiness T3.2): add the target's own image velocity (Kalman "
     "track velocity minus the camera motion of the last command) to the "
     "servo law, report eq. (20); (u, v) only; false = proportional law, as before"),
    ("radius_hold", "false",
     "H1 (readiness T3.1): while depth is valid, estimate the target fruit's "
     "own radius R_hat = r*Z_d/fx (report eq. 19, median of the visible "
     "frames) and use it in place of the cultivar prior in eq. (3); false = "
     "the prior throughout, as before"),
    ("image_guards", "true",
     "servo feature-loss guard (gain x feature_backoff_gain inside "
     "feature_margin_px of the edge) and camera-velocity saturation "
     "(camera_v_max_px_s); false = both inert, as before (defect #3, T2.2)"),
    ("joint_rate_clamp", "true",
     "hold every arm command to min(servo max_joint_rate, URDF velocity) per "
     "joint, scaling the whole vector (readiness T2.1); false = unbounded "
     "(reference - measured)/dt, as before (defect #4)"),
    ("joint_limit_margin_rad", "0.02",
     "no arm command carries a joint closer than this to its URDF limit (DART "
     "6.12 loses a velocity-commanded joint at its limit, gz-sim #1684); 0 = off"),
    ("transit_arrive_tol_rad", "0.02",
     "joint-space place legs succeed only when every joint is within this of "
     "its goal (defect #19 arrival check)"),
    ("joint_limit_zone_rad", "0.25",
     "D-68, MATH_SPEC Eq. (15b): within this of (limit - margin) a joint moving "
     "into its limit is faded out of the servo and jaw-line inverses; 0 = off"),
    ("pregrasp_jaw_dist_m", "0.14",
     "D-69: how far short of the fruit the jaw converges (the IBVS goal pixel "
     "and the blind advance). 0.065 put the goal fruit's lower 30 percent behind "
     "the gripper linkage in the camera image, and the detector lost it"),
    ("standoff_transit", "true",
     "D-71: before the coarse leg, a planned joint-space transit to a standoff "
     "pose that puts the fruit on the servo's goal ray with every joint outside "
     "the joint_limit_zone_rad fade-out; false = coarse PBVS from the current "
     "pose (it drove shoulder_y/base_y into their limits from home)"),
    ("target_rebind", "true",
     "D-72: when the detector restarts the locked fruit's track, adopt the new "
     "id within view_reacquire_gate_m (3D) or one target radius (image); "
     "false = the old id only"),
    ("standoff_elbow_min_rad", "0.0",
     "D-74: standoff and grasp poses keep elbow_y >= this (layout and sequencer); "
     "the negative-elbow branch turned the wrist camera onto the arm itself; nan = off"),
    ("standoff_base_z_max_rad", "0.05",
     "D-74: standoff and grasp poses keep base_z <= this. MEASURED on "
     "greenhouse_harvest.world: base_z stopped at +0.084 rad against the plant "
     "from home on every positive turn; nan = off"),
    # ONLINE JACOBIAN ESTIMATION (uncalibrated IBVS)
    ("jacobian_estimator", "none", "none | broyden | rls -- online correction of the "
                                   "IBVS image Jacobian (method ibvs or hybrid)"),
    ("jacobian_alpha", "", "Broyden step size in (0, 1]; empty keeps 0.3"),
    ("standoff_camera_z_min_m", "0.15",
     "D-75: the standoff pose's camera must sit at least this high in base_link "
     "(layout and sequencer). MEASURED on greenhouse_harvest.world: at 0.101 and "
     "0.123 m the camera saw a grey surface or the arm itself, at 0.157 (home) "
     "and 0.184 m it saw the fruit; nan = off"),
    ("advance_accept_short_m", "0.015",
     "D-75: an advance that stalls within this of the fruit centre still closes: "
     "the fruit centre is then inside the pads' span. FINGER_LEN/2 "
     "(potato_arm.urdf.xacro, 0.030/2); 0 = off"),
    ("place_transit_lift_m", "0.08",
     "D-77: the place transit lifts the jaw this far before turning base_z "
     "toward the bucket (the folded jaw swung into the crate); 0 = straight line"),
    ("backout_radial_completion", "true",
     "D-104: a canopy back-out that stops short of the clear radius (a lateral "
     "approach pinned base_z at its limit) finishes radially at the same yaw "
     "and height; false = fail the place, as before"),
    ("backout_radial_lifts_m", "0.04,0.08",
     "D-106: a radial back-out completion that stops short (base8 it7 seed 5: "
     "the camera-bar pedestal guard) is retried after raising the jaw by each of "
     "these (total, m); offline +0.04 cleared that stop; empty = none"),
    ("place_rim_approach", "above_rim",
     "D-106: legacy-path transit goal over the bucket. legacy = bucket pose + "
     "0.10 m (the jaw 0.010 m above the rim plane, the carried fruit below it "
     "over the first released fruit); above_rim = rim + one fruit diameter"),
    ("place_release_xy_tol_m", "0.04",
     "D-78: a place descent that stalls with the jaw within this of the drop "
     "point in xy (not below it) releases there; 0 = fail the place"),
    ("transit_planner", "legacy",
     "D-84: legacy = the hand-built transit sequences (D-71/D-73/D-77/#19); "
     "map = standoff, carry and return legs planned by Dijkstra on the "
     "traversal map (visual_servo_control/transit_map.py), shortcut and "
     "retimed without stops; falls back to legacy when the map has no path"),
    ("transit_map_cache_dir", "/home/jetson/ros2_ws/scratch_e2/transit_map_cache",
     "D-84: where the built traversal map is kept between runs"),
    ("place_drop_clearance_m", "-1.0",
     "D-87: >= 0 puts the release point at bucket floor + fruit radius + this "
     "(floor from /robot_description); < 0 = bucket pose + 0.03 m, as before"),
    ("place_drop_spread", "false",
     "D-96: spread successive releases over the bucket floor (MATH_SPEC Eq. 67), "
     "one fruit diameter apart, farthest from the earlier releases; needs "
     "place_drop_clearance_m >= 0"),
    ("place_spread_raise_max_m", "0.02",
     "D-108: a spread drop candidate counts only if its drop pose clears the "
     "bucket within this raise above the drop point (PP20 it7/it8: drops raised "
     "0.06 m landed 0.12-0.19 m from their aim); < 0 = off"),
    ("place_release_confirm_max_s", "0.0",
     "D-110: after opening at the drop, wait up to this many sim s more until "
     "the wrist load cell shows the fruit gone (added load < 0.25 x fruit "
     "weight); 0 = off (fixed 1.0 s, as before)"),
    ("advance_target", "ranked",
     "D-88: ranked = the open-loop advance aims at the candidate's 3-D point "
     "from the ranking view (as before); handoff = at the point the servo "
     "measured when it converged (image for the direction, its own range); "
     "handoff_lateral (D-93) = that point's offset across the tool axis only, "
     "with the ranked depth and the nominal advance"),
    ("radius_adapt", "false",
     "D-85: the sequencer's slow zone, clear radius and carried-fruit sphere "
     "use the servo's held per-fruit radius (needs radius_hold:=true)"),
    ("radius_predict", "false",
     "D-85: the servo replaces a clipped/occluded blob's size by the size "
     "predicted from the held radius (needs radius_hold:=true)"),
    ("radius_hold_min_frames", "",
     "H1: frames before the held radius replaces the prior; empty keeps 7"),
    ("range_fusion", "switch",
     "D-86 (hybrid): switch = stereo while valid, else radius (as before); "
     "fused = inverse-variance mean of both while both are valid and the "
     "radius is the held one"),
    ("transit_hold_at_end", "false",
     "D-91: command zero velocity once after every streamed transit trajectory "
     "(the velocity controller otherwise keeps the last tick's command); "
     "false = as before"),
    ("search_persist", "false",
     "D-89: with picks left and nothing to rank, return to the observation "
     "pose and look again before ending the harvest; false = end, as before"),
    ("open_wait_always", "true",
     "D-90: false skips the 2 s jaw-open wait before the advance when the "
     "fingers already read open; true = always wait, as before"),
    ("approach_slow_speed_mps", "",
     "jaw speed inside the slow zone of the advance, m/s; empty keeps the "
     "sequencer's own approach_slow_speed"),
    ("placement_target", "base_bucket",
     "D-79: what the placement score checks the released fruit against: "
     "base_bucket = the bucket on the arm base (bucket_link; the drop point is "
     "defined in base_link), crate = the world crate model, which only sits "
     "under the drop point when base_link is at its bench pose"),
    ("slow_whole_advance", "false",
     "true = the whole blind advance at approach_slow_speed (0.003 m/s); false "
     "= only the last fruit_radius + approach_slow_zone (D-69: a 0.14 m advance "
     "at 0.003 m/s outlasts move_timeout_s)"),
    ("home_timeout_s", "300.0",
     "sim seconds home_pose waits for active controllers and then for home; "
     "its own 60 s default ran out on greenhouse_harvest.world while the "
     "synthetic_anchor layout search loaded the CPU (controllers were active)"),
    ("transit_settle_s", "3.0",
     "sim seconds a joint-space leg may take past its schedule to arrive"),
    ("cmd_arbiter", "true",
     "one source commands the arm at a time: home_pose, the servo and the "
     "sequencer publish on /arm_cmd/<source> and arm_cmd_arbiter forwards only "
     "the owner the sequencer names (readiness T1.4); false = all three on the "
     "controller topic, as before (defect #5)"),
    ("approach_timeout_abort", "true",
     "a fine approach that ends without converging backs out and takes the "
     "next candidate; false = the former behaviour (advance anyway, defect #2)"),
    ("release_on_fail", "true",
     "open the fingers after a failed verification or detach before the next "
     "candidate; false = the former behaviour (fruit carried into the next pick)"),
    ("grasp_radius_m", "0.06",
     "how close a fruit must be to the jaw centre to count as held (scorer, "
     "legacy check) and to be welded (attach node)"),
    ("score_grasps", "true",
     "run grasp_scorer: ground-truth score of every grasp, logged beside the "
     "sensor verdict to <out_dir>/grasp_scores.jsonl. Scoring only"),
    ("wall_budget_s", "0.0", "total WALL budget from launch; 0 = unlimited (default)"),
    ("base_reposition", "false", "Plan C: move mobile base per target to bring fruit into reach shell"),
    ("tomato_layout", "", "near_arm = Plan B: max_picks FK-sampled, visible, "
                           "canopy-clear tomatoes; synthetic_anchor = Plan H: "
                           "FK-sampled with NEW pedicel anchors; empty = original"),
    ("layout_samples", "100000", "near_arm/synthetic_anchor joint-space samples"),
    ("layout_separation_m", "0.08", "near_arm/synthetic_anchor minimum centre separation (>= 0.08 m)"),
    ("layout_clearance_m", "0.01", "near_arm/synthetic_anchor sphere-to-canopy minimum gap (m)"),
    ("layout_output", "", "near_arm/synthetic_anchor map/layout artifact directory; empty = log only"),
    # THE CROP IS TWO CONFIGURATIONS ON ONE PLANT, and D-38 records why.
    #
    # MEASURED 2026-09-04: one spawned fruit costs as much as 17 leaflets, and
    # 24 fruit are 81% of the whole RTF budget. The plant itself is cheap --
    # the full 8-truss, 56-anchor, 73-leaflet scaffold at 7 fruit runs at -29%
    # against baseline, against -64% at 24 fruit. So the model is shared and
    # only the CROP is switched:
    #
    #   crop:=harvest      6 fruit.  RTF ~0.079 (-25%), ~20 min/episode. For
    #                      grasp, throughput and anything timed. All 4 fruit
    #                      the sequencer can actually reach are included --
    #                      reach_z_abs_m = 0.06 admits only a 12 cm band, and
    #                      growing the plant did not widen it (4 before, 4
    #                      after).
    #   crop:=perception  24 fruit.  RTF ~0.037 (-64%), ~50 min/episode. For
    #                      detection, association and occlusion. MEASURED: the
    #                      association-failure rate goes 0.24% -> 12.6% between
    #                      these two, which is the pressure the density exists
    #                      to create and the reason this configuration is worth
    #                      its cost.
    #
    # `num_fruit` still overrides, and empty means "the one `crop` selects" --
    # the same shape as `world` above. 60 WAS A LIE and is gone: the plant
    # carries 56 anchors and carried 18 before, so 60 exceeded both.
    #
    # A THIRD CROP, "density", REQUESTS EVERY ANCHOR THE RESOLVED SCENE HAS.
    # D-48. `harvest` and `perception` are fixed counts by design (D-38: they
    # exist to hold RTF and association-failure rate at a KNOWN point, not to
    # show the whole plant), so growing a scene's own anchor table -- D-46,
    # D-47 took `tomato_plant_aoc` from 10 to 112 -- silently makes `harvest`
    # show a smaller and smaller fraction of it. `crop:=density` is the
    # opposite policy: it is NOT a fixed number (see `_density_count`), it
    # reads whichever anchor table the resolved `world` actually loads and
    # asks for all of it, so "did the fruit I just generated actually show
    # up" has one command that answers it regardless of how many there are.
    # RTF is UNMEASURED for this crop -- with 112 anchors on `tomato_plant_aoc`
    # expect it to be worse than `perception`'s 24-fruit -64%, not better.
    ("crop", "harvest", "harvest = 6 fruit, fast, for grasp and timing; "
                        "perception = 24 fruit, slow, for detection and "
                        "association (D-38); density = every anchor the "
                        "resolved scene's table declares, for verifying a "
                        "crop was actually generated (D-48, RTF unmeasured)"),
    ("num_fruit", "", "how many fruit to hang; empty = the one `crop` selects. "
                      "A request, not a promise -- fruit_field clamps it and "
                      "says so at WARN"),
    ("reach_bias", "", "1.0 = only reachable anchors; below 1.0 = keep every "
                       "reachable anchor and hang the rest as clutter. Empty "
                       "= the one `crop` selects"),
    ("seed", "2", "which anchors get fruit. Reproducible."),
    # THE ARM'S START POSE. Empty = DERIVED (scene_geometry.approach_q), and
    # the derivation prints both the pose it chose and sim_params.yaml's
    # nominal_q baseline with the clearance and FOV counts of each, so a run's
    # own log records which it flew and by how much they differ. The BASELINE
    # is [0.0, -2.0995, 2.7322, 1.3708, 0.0]; pass it here to reproduce a
    # stored pre-D-62 result exactly. Five comma-separated radians, in the
    # order base_z, base_y, shoulder_y, elbow_y, wrist_rot.
    # Validator rejects any home_q outside the shared controller/planner limits
    # at launch time (yaw +-90deg, base_pitch -135..0deg, shoulder 0..180deg,
    # wrist_pitch +-90deg, wrist_rot +-58.5..+67.5deg).
    ("approach_q", "", "five comma-separated joint radians for the arm's "
                       "start pose (base_z, base_y, shoulder_y, elbow_y, wrist_rot); "
                       "empty = derived to clear the canopy. "
                       "Pass 0.0,-2.0995,2.7322,1.3708,0.0 for the "
                       "pre-D-62 baseline. "
                       "Pass 0.0,-1.3,2.3,1.0,0.0 for the offline-search optimum."),
    # THE COST OF crop:=density, AND THE ONE LEVER ON IT. MEASURED on this
    # machine, greenhouse_harvest.world, nvpmodel/jetson_clocks NOT applied
    # (both absent from this container): crop:=harvest (6 fruit) ran at RTF
    # 0.0265 and crop:=density (98 fruit) at RTF 0.0030. At 0.0030 a 90 s
    # (sim) servo window is 8.3 HOURS of wall clock, which is why `density`
    # carried "RTF unmeasured" above and was in practice not runnable.
    # `static` spends that cost only on fruit the sequencer can actually
    # accept. See fruit_field.clutter_physics for why it is sound for clutter
    # and what it gives up.
    ("clutter_physics", "dynamic", "dynamic = every fruit is a full dynamic "
                                   "body (default; what stored baselines "
                                   "used). static = fruit outside the reach "
                                   "shell spawn visual-only: still occluding "
                                   "and still detected, but no collision, no "
                                   "pedicel joint, and not pickable"),
    # PART A FIX (D-53). Passed straight through to ua_ibvs_sim/bringup.launch.py,
    # which already declares these and derives a default when both are empty --
    # see scene_geometry.base_xy_world. Exposed here (not just there) so the
    # sweep UI can set them without reaching into the included launch file.
    ("base_x_world", "", "world X of base_link; empty = derived to maximise "
                        "reachable fruit for this (scene, arm, world). See "
                        "scene_geometry.base_xy_world and D-53"),
    ("base_y_world", "", "world Y of base_link; empty = derived, same as "
                        "base_x_world"),
    # Base Z and yaw -- exposed so the optimal base pose from offline search
    # can be set without modifying the derived logic. Empty = derived.
    ("base_z_world", "", "world Z of base_link; empty = derived from scene_geometry.base_z_world"),
    ("base_yaw_world", "", "world yaw of base_link (rad); empty = 0.0"),
    ("servo_timeout_s", "90.0", ""),
    # GENEROUS ON PURPOSE, and measured rather than guessed: on this machine
    # Fortress needs ~60 s of wall clock to finish loading, the controller
    # spawners are given a 120 s switch timeout for exactly that reason
    # (bringup.launch.py), and the crop cannot be hung until the scaffold's
    # anchor links appear on the pose stream -- MEASURED at 0.5 s after the
    # scaffold loads, but the scaffold is the slow part. Starting early does
    # not fail loudly: it servos from a collapsed pose against an empty image.
    ("pipeline_delay_s", "45.0",
     "minimum WALL delay from launch before starting servo/sequencer; "
     "verified controller activation is also required"),
    # SEPARATE FROM pipeline_delay_s, AND THE TWO MEASURE DIFFERENT CLOCKS.
    # Conflating them double-counts: the launch timer would wait 45 s of wall
    # clock for the simulator to load and the sequencer would then wait 45 s of
    # SIM time on top, which at this world's real-time factor is several more
    # minutes of doing nothing.
    #   pipeline_delay_s  WALL, waiting for the SIMULATOR TO LOAD.
    #   settle_s          SIM,  waiting for the SCENE TO SETTLE once it has.
    # The sequencer also gates on the crop actually existing (_startup), so
    # this is a settle margin on top of a real readiness check, not the
    # readiness check itself -- which is why it can be short.
    ("settle_s", "8.0", "sim seconds the sequencer settles before its first "
                        "pick, on top of waiting for the crop to exist"),
    ("out_dir", os.path.join(os.path.expanduser("~"), "potato_arm_runs"), ""),
    # THE CAMERA IS AN ORBBEC GEMINI 305 (D-55). Empty = gemini305.yaml's
    # sim.stereo_default, which stays false until the second imager's render
    # cost is approved. true = genuine SGBM stereo depth feeds the detector,
    # and so the hybrid law's metric range.
    ("stereo", "", "true = genuine Gemini 305 stereo depth for perception; "
                   "empty = gemini305.yaml sim.stereo_default"),
    ("gripper_type", "simple", "simple | minsight -- simple = original prismatic fingers (default); minsight = parallel sliding tactile gripper from minsight_description"),
    ("camera_rate", "12.0", "6 Hz is the rate every result was produced at; "
                           "30 costs ~12x real time here"),
    # Depth-color timestamp sync tolerance. The detector matches depth frames
    # to color frames by stamp; at low RTF the effective frame period grows,
    # so the default 0.20s (one frame at 6 Hz) becomes too tight. Empty keeps
    # the detector's own default (0.20s).
    ("depth_max_skew_s", "", "max image-depth stamp difference for pairing; "
                           "empty keeps detector default 0.20s"),
    # ------------------- experiment-UI tunables (Part B) -------------------
    # All empty-default = "keep the node's own default", the same shape as
    # base_x_world/reach_bias/etc above -- a sweep tool can set these without
    # any of them costing anything on a run that does not touch them.
    ("ibvs_lambda", "", "override the servo law's own constant gain "
                        "(servo.launch.py lambda_); empty keeps the law's own"),
    # readiness T3.3: the adaptive gain schedule (13); empty = params.py's.
    # Candidate lambda_inf 2.0 (report Table XII): visual_servo_control/config/
    # gain_schedule_candidates.yaml -- a candidate, NOT the default.
    ("servo_lambda_0", "", "schedule gain at zero error; empty keeps params.py's"),
    ("servo_lambda_inf", "", "schedule gain at large error; empty keeps params.py's"),
    ("servo_lambda_dot_0", "", "schedule slope at zero error; empty keeps params.py's"),
    # ----------------------------------------------------------- SPEED (D-56)
    # How fast the law may drive the arm during the servo, and how fast the
    # open-loop advance and the transit legs run. Empty = each node's own
    # declared default, which is the D-56 BASELINE every stored result was
    # produced at (the values live in each node; they are not restated here --
    # the copy this comment carried said step_frac 0.5 against params.py's 0.4).
    # They are separate arguments rather than one scale so a sweep can move the
    # one that actually binds; D-56 measures which that is.
    ("placement_objective", "", "outer_surface | reach_fov -- what the derived "
                                "base pose maximises on a world that derives "
                                "one (greenhouse); empty = outer_surface (D-56)"),
    ("servo_max_joint_rate", "", "IBVS per-joint velocity ceiling, rad/s; "
                                 "empty keeps 0.8"),
    ("servo_max_joint_step", "", "IBVS per-update joint ceiling, rad; "
                                 "empty keeps 0.05"),
    ("servo_step_frac", "", "IBVS commanded image motion per frame, as a "
                            "fraction of the fruit's apparent radius; empty "
                            "keeps params.py's (the 0.5 written here was stale: 0.4)"),
    ("advance_speed_mps", "", "open-loop advance speed onto the fruit, m/s; "
                              "empty keeps 0.04"),
    ("plan_vmax", "", "transit-leg joint speed ceiling, rad/s; empty keeps "
                      "0.8, which is the URDF's 1.5 rad/s divided by the "
                      "quintic's 1.875 peak/mean factor"),
    ("ibvs_damping", "", "override damped_pinv's damping k; empty keeps "
                        "visual_servo_control/params.py's (the 0.04 written "
                        "here was stale: 0.06)"),
    # SINGULARITY RECOVERY (Phase 7)
    ("singularity_recovery_enabled", "", "enable null-space recovery when near-singular; empty keeps true"),
    ("singularity_recovery_gain", "", "gain for recovery null-space step; empty keeps 0.5"),
    ("singularity_recovery_max_step", "", "max joint step for recovery, rad; empty keeps 0.02"),
    ("target_stationary_px_s", "", "target velocity threshold px/s for stationary; empty keeps 2.0"),
    ("reach_min_m", "", "override the sequencer/fruit_field reach shell's "
                       "inner radius; empty keeps 0.24 m"),
    ("reach_max_m", "", "override the reach shell's outer radius; empty "
                       "keeps 0.32 m"),
    ("reach_z_abs_m", "", "override the reach shell's height half-band; "
                         "empty keeps 0.06 m"),
    ("sim_params_path", "", "override config/sim_params.yaml (detector/"
                           "depth-perturbation tuning) with an alternate "
                           "file; empty uses the installed default. Passed "
                           "to depth_perturb's own `sim_params` parameter, "
                           "never edits the installed file"),
    ("biophysics_path", "", "override config/tomato_biophysics.yaml (calyx "
                           "geometry) with an alternate file; empty uses "
                           "the installed default. Passed to fruit_field's "
                           "own `biophysics_path` parameter"),
    # ABSICS VERIFICATION (Phase 7)
    ("verify_distance_m", "", "distance threshold (m) to confirm detachment; empty keeps 0.05"),
    # APPROACH POSE OPTIMIZER -- default FALSE so the offline-search pose is used
    # without being overridden. Set true to re-enable the optimizer.
    ("approach_optimizer", "false", "true = search base-aware approach pose; false = use nominal_q/approach_q from launch (default)"),
    # FAST PICK & PLACE (Phase 5)
    ("fast_mode", "true", "enable fast pick-and-place state machine with trajectory blending"),
    ("transit_vmax", "", "fast mode: transit velocity ceiling rad/s; empty = the "
                         "servo's max_joint_rate (0.8), the ceiling every command "
                         "is held to (readiness T2.1)"),
    ("transit_accel", "", "fast mode: transit acceleration rad/s^2; empty keeps 2.0"),
    ("return_near_next", "true", "fast mode: return near next target instead of home"),
    ("parallel_perception", "true", "fast mode: run perception during transport"),
    ("blend_radius_m", "", "fast mode: trajectory blend radius m; empty keeps 0.015"),
    # PICK-AND-PLACE FSM (Phase 8)
    ("blob_search_timeout_s", "1.2", "timeout per search view before sweeping, seconds"),
    ("search_step_deg", "15.0", "angular sweep step for blob search, degrees"),
    ("max_search_sweeps", "12", "max sweep steps before giving up (full pan = 360/step)"),
    ("bucket_frame_topic", "/bucket_tf_pose", "topic to query bucket pose (PoseStamped)"),
    ("picking_switch_radius_m", "0.10", "PBVS-to-IBVS switch radius (m)"),
    ("intermediate_pose_q", "", "safe intermediate joint pose (5 comma-separated rad); empty = derived"),
    ("fsm_log_summary", "true", "emit structured summary log at end of run"),
)

def _setup(context, *args, **kwargs):
    def arg(n):
        return LaunchConfiguration(n).perform(context)

    def flag(n):
        return arg(n).lower() in ("1", "true")

    # The controller's input. With cmd_arbiter each commanding node publishes
    # on /arm_cmd/<source> instead and arm_cmd_arbiter alone writes here.
    ARM_CMD_TOPIC = "/arm_velocity_controller/commands"
    # readiness T4.3: where perception reads its images (through the delay
    # relay when image_latency:=true) and where the arbiter writes (through
    # the actuator stage when actuator_errors:=true)
    _lat = flag("image_latency")
    if arg("perception_depth") not in ("32FC1", "16UC1"):
        raise ValueError("perception_depth:=%s is not 32FC1 | 16UC1" % arg("perception_depth"))
    _depth_src = ("/gemini305/depth/image_mm" if arg("perception_depth") == "16UC1"
                  else "/gemini305/depth/image_perturbed")
    COLOR_IN = "/gemini305/color/image_delayed" if _lat else "/gemini305/color/image_raw"
    DEPTH_IN = "/gemini305/depth/image_delayed" if _lat else _depth_src
    ARBITER_OUT = ("/arm_velocity_controller/commands_raw" if flag("actuator_errors")
                   else ARM_CMD_TOPIC)
    if flag("actuator_errors") and not flag("cmd_arbiter"):
        raise ValueError("actuator_errors:=true needs cmd_arbiter:=true (the lag sits "
                         "between the arbiter and the controller)")

    def _cmd_topic(source):
        return "/arm_cmd/" + source if flag("cmd_arbiter") else ARM_CMD_TOPIC

    scene = arg("scene")
    method = arg("method")
    if method not in ("ibvs", "pbvs", "hybrid"):
        raise RuntimeError(
            "method:=%r is not one of ibvs, pbvs, hybrid. Refusing to guess: "
            "launching the wrong law silently produces a whole condition's "
            "results under the wrong arm of the ablation." % method)

    # THE ARM IS VALIDATED HERE, AND THE ONLY REASON IT WAS NOT BEFORE IS THAT
    # THE FAILURE WAS SILENT. `arm:=generic6r` used to bring the whole scene up
    # perfectly and then hang three nodes forever with nothing in any log --
    # the one failure mode this workspace's conventions exist to prevent
    # (the development notes: never a bare verdict; and this file already refuses to guess
    # on `method` for the same reason). scene_geometry owns the message
    # because it owns the measurement behind it.
    why = SG.check_pick_place(arg("arm"))
    if why:
        raise RuntimeError(why)
    why = SG.check_mounting(arg("arm"), scene)
    if why:
        raise RuntimeError(why)

    # Plan B places new centres instead of filtering the old anchor centres.
    tomato_layout = arg("tomato_layout")
    _layout_crop = arg("crop")
    _layout_num_fruit = arg("num_fruit")
    _layout_reach_bias = arg("reach_bias")
    _layout_clutter_physics = arg("clutter_physics")
    _layout_seed = arg("seed")
    if tomato_layout == "near_arm":
        if scene != "bio" or int(arg("max_picks")) <= 0:
            raise RuntimeError("near_arm requires scene:=bio and max_picks > 0")
        _layout_crop = "harvest"
        _layout_num_fruit = arg("max_picks")
    elif tomato_layout == "synthetic_anchor":
        if scene != "bio" or int(arg("max_picks")) <= 0:
            raise RuntimeError("synthetic_anchor requires scene:=bio and max_picks > 0")
        _layout_crop = "harvest"
        # An explicit crop count permits one attempted pick on the SAME
        # four-fruit diagnostic layout. Empty retains max_picks coupling.
        _layout_num_fruit = arg("num_fruit") or arg("max_picks")
    elif tomato_layout:
        raise RuntimeError(
            "tomato_layout:=%r is not one of '', 'near_arm', 'synthetic_anchor'."
            % tomato_layout)

    sim_pkg = get_package_share_directory("ua_ibvs_sim")
    bringup_pkg = get_package_share_directory("potato_arm_bringup")

    # base_link's pose above the world origin. It is set by the plant, and
    # the sequencer needs the SAME numbers bringup.launch.py spawned the
    # description with, because it subtracts them to compare world-frame
    # fruit poses against base-frame jaw positions. Both files now read them
    # from scene_geometry rather than each carrying the expression, which is
    # what let the two drift apart by a metre on the generic6r branch.
    #
    # PART A/B FIX (D-53/D-54). Empty base_x_world/base_y_world (the
    # default) means "derive all three" -- see
    # scene_geometry.base_xyz_world's docstring: on the greenhouse world
    # this also moves base_z off its documented 1.00, because the
    # reach-only placement (D-53) MEASURED 0 picks in a live
    # `harvest_all:=true` trial (fruit inside the jaw's reach shell were not
    # inside the camera's home-pose field of view). Elsewhere this returns
    # exactly base_z_world(scene, arm) and (0, 0), unchanged from before D-53.
    world_path = _world_path(arg("world"))
    _bx_arg, _by_arg = arg("base_x_world"), arg("base_y_world")
    _bz_arg, _byaw_arg = arg("base_z_world"), arg("base_yaw_world")
    if not _bx_arg and not _by_arg and not _bz_arg and not _byaw_arg:
        base_x_world, base_y_world, base_z_world = SG.base_xyz_world(
            scene, arg("arm"), world_path,
            objective=arg("placement_objective") or None)
        base_yaw_world = 0.0
    else:
        base_x_world = float(_bx_arg) if _bx_arg else 0.0
        base_y_world = float(_by_arg) if _by_arg else 0.0
        base_z_world = float(_bz_arg) if _bz_arg else SG.base_z_world(scene, arg("arm"))
        base_yaw_world = float(_byaw_arg) if _byaw_arg else 0.0

    # THE START POSE, resolved ONCE here and forwarded to all three consumers:
    # the spawn (through bringup's xacro), home_pose_node's `home`, and the
    # sequencer's `home_q` for the return leg. Those three used to hold three
    # separate transcriptions of the same vector -- the exact shape of defect
    # the development notes' standing rule names, and one of them (sim_params.yaml's
    # nominal_q) carries a comment saying it is only valid at a base_z this
    # scene no longer uses. Resolved AFTER base_*_world because the derivation
    # scores poses against the canopy at that base. D-62.
    _aq_arg = str(arg("approach_q")).strip()
    if _aq_arg:
        _approach_q = [float(v) for v in _aq_arg.replace(";", ",").split(",")]
        if len(_approach_q) != 5:
            raise RuntimeError(
                "approach_q:=%r has %d values; it needs 5, in the order "
                "base_z, base_y, shoulder_y, elbow_y, wrist_rot."
                % (_aq_arg, len(_approach_q)))
        # VALIDATOR: reject any home_q outside the shared controller/planner limits
        # yaw (base_z) +-90deg, base_pitch (base_y) -135..0deg, shoulder 0..180deg,
        # wrist_pitch (elbow_y) +-90deg, wrist_rot +-58.5..+67.5deg.
        _joint_limits = [
            (-1.5708, 1.5708),   # base_z (yaw)
            (-2.3562, 0.0),      # base_y (base pitch)
            (0.0, 3.1416),       # shoulder_y
            (-1.5708, 1.5708),   # elbow_y (wrist pitch)
            (-1.021, 1.178),     # wrist_rot
        ]
        for i, (lo, hi) in enumerate(_joint_limits):
            if not (lo <= _approach_q[i] <= hi):
                raise RuntimeError(
                    "approach_q[%d] (%.4f) outside planner limits [%.4f, %.4f] rad. "
                    "Joint order: base_z, base_y, shoulder_y, elbow_y, wrist_rot."
                    % (i, _approach_q[i], lo, hi))
    else:
        if tomato_layout == "near_arm" or tomato_layout == "synthetic_anchor":
            # Defined observation pose for the artificial crop. Explicit
            # approach_q wins; the original optimizer remains the default.
            from ua_ibvs_sim.camera_fk import default_home_q
            _approach_q = list(default_home_q(sim_pkg).values())
        elif arg("approach_optimizer").lower() in ("false", "0"):
            from ua_ibvs_sim.camera_fk import default_home_q
            _approach_q = list(default_home_q(sim_pkg).values())
        else:
            _approach_q = SG.approach_q(scene, arg("arm"), world_path)
    # The string form bringup takes, built from the SAME list the nodes get.
    _approach_q_s = ",".join("%.6f" % v for v in _approach_q)

    # THE BELIEVED FRUIT RADIUS IS LOAD-BEARING FOR IBVS, and it is NOT the
    # same number in the two scenes. IBVS takes its range from the apparent
    # radius of a fruit of ASSUMED size, Z = fx*R/r, so a belief that
    # disagrees with the world scales every range by the same ratio -- and
    # therefore every depth-dependent term of the interaction matrix.
    #
    #   bench  0.035  ua_ibvs_sim's tomato_plant ships a 35 mm sphere. D-23
    #                 records what it cost when three defaults said 20 mm.
    #   bio    0.0193 the MEDIAN of the 18 biological anchors, which run
    #                 10.8..23.0 mm (config/fruit_anchors.yaml). Believing the
    #                 bench's 35 mm here would put a 1.81x range error into
    #                 every frame -- MEASURED from the anchor table, not
    #                 estimated.
    #
    # THE SPREAD IS REAL AND IS NOT REMOVED BY PICKING THE MEDIAN. A 10.8 mm
    # fruit still yields a range 1.8x short of the truth and a 23 mm one 1.2x
    # long. That error is the ASSUMPTION IBVS makes, not a bug in this launch;
    # it is exactly what a biological plant is here to expose, and PBVS does
    # not make it. Report the believed radius with any IBVS result on this
    # scene.
    # DERIVED FROM THE CULTIVAR, not restated. `fruit_r = 0.0193` was a third
    # independent copy of a fact the biophysics chain already owns, and it went
    # stale the moment the cultivar changed (Bathiya is 0.0274 m). It now comes
    # from the anchor table's `meta`, written by
    # ua_ibvs_sim/scripts/derive_pedicel_meta.py. The bench scene keeps its
    # literal because model://tomato_plant ships one fixed 35 mm sphere that no
    # cultivar table describes. See D-43 step 1d(a).
    fruit_r = _bio_fruit_radius(sim_pkg) if scene == "bio" else 0.035

    # THE DETECTOR'S RADIUS ACCEPTANCE WINDOW MUST CONTAIN THE FRUIT THIS
    # SCENE ACTUALLY GROWS, and by default it does not.
    #
    # MEASURED, and it cost a whole isolation run to find: `tomato_detector`
    # defaults to `r_obs_min_m` 0.008 .. `r_obs_max_m` 0.032, while
    # ua_ibvs_sim's own bench plant ships a fruit of radius **0.035** -- above
    # the cap. On `scene:=bench` the detector therefore tracked all three fruit
    # and ACCEPTED NONE of them, 0% over 223 frames, so the servo law never
    # received a detection, never ticked once, and the sequencer failed with
    # "servo did not converge in 90s". Nothing in the log said why: the gate
    # logs LOCK/RELEASE TRANSITIONS, and a track that never locks never
    # transitions.
    #
    # Confirmed causally in the same session: raising r_obs_max_m to 0.045 mid
    # run took acceptance from 0% to 72% and locked all three tracks, with
    # measured R_obs of 35.4 .. 49.5 mm.
    #
    # The window is derived from the scene's fruit rather than hardcoded,
    # because the two scenes differ by more than 2x:
    #   bench  one uniform 35 mm sphere
    #   bio    18 anchors spanning 10.8 .. 23.0 mm (config/fruit_anchors.yaml)
    # The margin is generous on purpose. R_obs is a MEASURED radius that
    # carries the range error with it -- on the bench a true 35 mm fruit was
    # observed at 35.4 .. 49.5 mm -- so a window sized tightly to the true
    # radius rejects the fruit whenever the range estimate is off, which is
    # exactly when the detector is most needed.
    if scene == "bio":
        r_obs_min, r_obs_max = 0.006, 0.036      # 10.8 .. 23.0 mm, x0.55/x1.6
    else:
        r_obs_min, r_obs_max = 0.018, 0.058      # 35 mm, x0.5 / x1.65

    # THE CAMERA, from its one spec file (D-55). Resolved here only for the
    # values this launch hands to nodes that cannot read the spec themselves;
    # bringup.launch.py resolves the same file for the renderer.
    _cam_geo = G305.sim_geometry(G305.load())
    _stereo_on = G305.stereo_enabled(arg("stereo"))

    # ======================= 1. SCENE, ARM, CROP ==========================
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sim_pkg, "launch", "bringup.launch.py")),
        launch_arguments={
            "arm": arg("arm"),
            "scene": scene,
            "base": arg("base"),
            "gui": arg("gui"),
            "paused": "false",
            "num_fruit": _num_fruit(_layout_crop, _layout_num_fruit, sim_pkg, world_path),
            "reach_bias": _reach_bias(_layout_crop, _layout_reach_bias),
            "clutter_physics": _layout_clutter_physics,
            "seed": _layout_seed,
            "tomato_layout": tomato_layout,
            "layout_samples": arg("layout_samples"),
            "layout_separation_m": arg("layout_separation_m"),
            "layout_clearance_m": arg("layout_clearance_m"),
            # D-70: the servo's standoff pose must be reachable too, with
            # every joint outside the Eq. (15b) fade-out zone
            "layout_standoff_m": str(float(arg("pregrasp_jaw_dist_m"))),
            "layout_joint_margin_rad": str(float(arg("joint_limit_margin_rad"))
                                           + float(arg("joint_limit_zone_rad"))),
            "layout_elbow_min_rad": arg("standoff_elbow_min_rad"),
            "layout_base_z_max_rad": arg("standoff_base_z_max_rad"),
            "layout_camera_z_min_m": arg("standoff_camera_z_min_m"),
            "layout_output": arg("layout_output"),
            "rigid_carry": _rigid_carry(arg),
            "track_weld_state": arg("track_weld_state"),
            "confirm_attach": arg("confirm_attach"),
            "weld_publisher": arg("weld_publisher"),
            "grasp_radius_m": arg("grasp_radius_m"),
            "grip_force_max_n": arg("grip_force_max_n"),
            "pedicel_twist": arg("pedicel_twist"),
            "headless_rendering": arg("headless_rendering"),
            "hand_eye_err_xyz": _hand_eye(arg)[0],
            "hand_eye_err_rpy": _hand_eye(arg)[1],
            "camera_rate": arg("camera_rate"),
            "stereo": arg("stereo"),
            "world": world_path,
            # PART A FIX (D-53): pass the RESOLVED values through, not the
            # raw (possibly empty) launch args -- bringup.launch.py would
            # otherwise re-derive independently and could disagree if its
            # own default ever changes.
            "base_x_world": "%.4f" % base_x_world,
            "base_y_world": "%.4f" % base_y_world,
            # AND Z. Forwarding only x and y let bringup.launch.py replace the
            # derived mounting height with the scene default, so the arm flew
            # at a height the placement search never scored (D-56).
            "base_z_world": "%.4f" % base_z_world,
            "base_yaw_world": "%.4f" % base_yaw_world,
            "biophysics_path": arg("biophysics_path"),
            "placement_objective": arg("placement_objective"),
            "reach_min_m": arg("reach_min_m"),
            "reach_max_m": arg("reach_max_m"),
            "reach_z_abs_m": arg("reach_z_abs_m"),
            "verify_distance_m": arg("verify_distance_m"),
            "target_source": arg("target_source"),
            "base_reposition": arg("base_reposition"),
            "approach_optimizer": arg("approach_optimizer"),
            # FORWARDED, not left to be re-derived. Same reason base_*_world is
            # forwarded (D-53): bringup would otherwise run its own search, and
            # two searches that ever disagree would spawn the arm at one pose
            # and drive it to another.
            "approach_q": _approach_q_s,
            "gripper_type": arg("gripper_type"),
        }.items())

    # ===================== 2. HOME POSE, THEN PERCEPTION ==================
    # home_pose drives the arm off the controllers' zero command and then
    # stands down. It must exist even in a one-command launch -- especially
    # there: nobody is going to type the home command by hand before the
    # sequencer starts.
    # `home` IS THE SAME VECTOR THE ARM WAS SPAWNED AT, and passing it here is
    # what makes that true. home_pose_node's DEFAULT_HOME is the pre-D-62
    # nominal_q; leaving it unset would spawn the arm at the derived pose and
    # then drive it to the old one, which looks like a controller fault and is
    # a launch that disagrees with itself.
    home = Node(
        package="visual_servo_control", executable="home_pose_node",
        output="screen",
        parameters=[{"use_sim_time": True, "home": _approach_q,
                     "command_topic": _cmd_topic("home_pose"),
                     "joint_rate_clamp": flag("joint_rate_clamp"),
                     "joint_limit_margin_rad": float(arg("joint_limit_margin_rad")),
                     "timeout_s": float(arg("home_timeout_s")),
                     # D-83: started only after CONTROLLERS_READY (gates below)
                     "controllers_preverified": True}])

    # THE PERTURBED DEPTH STREAM, and it is not optional.
    # the development notes: "Controller code subscribes to /gemini305/depth/image_perturbed,
    # never /gemini305/depth_gt/image_raw -- the clean stream inflates every
    # robustness result." WHICH depth feeds it follows `stereo`, through the ONE
    # mapping in ua_ibvs_sim.gemini305: genuine stereo, or the render (D-55).
    # Nothing else in this launch publishes it, so without this node
    # the detector's depth subscription is dead and every detection comes back
    # table_frame_valid = false. That degrades quietly rather than failing:
    # IBVS still works (it ranges from the apparent radius) and PBVS silently
    # has nothing at all.
    depth = Node(
        package="ua_ibvs_sim", executable="depth_perturb", output="screen",
        # sim_params: "" (the default) means sim_config.default_path() --
        # depth_perturb reads its noise model from THAT file (D-53 UI
        # tunables), never a copy restated here.
        parameters=[dict({"use_sim_time": True,
                          "sim_params": arg("sim_params_path")},
                         **G305.depth_perturb_params(_stereo_on))])

    # THE DETECTOR'S INPUTS ARE PRIVATE TOPICS AND MUST BE REMAPPED.
    # It subscribes to ~/image, ~/depth and ~/camera_info by design, so that
    # one node can be pointed at a simulated or a real camera without editing
    # it. The cost is that starting it with no remappings gives a node that
    # comes up healthy, logs its configuration, and subscribes to three topics
    # nothing publishes -- MEASURED here as "waiting for camera_info" from the
    # servo law three layers downstream, with the detector itself reporting no
    # fault at all.
    detector = Node(
        package="tomato_detector", executable="tomato_detector_node",
        name="tomato_detector", output="screen",
        remappings=[
            ("~/image", COLOR_IN),
            ("~/depth", DEPTH_IN),
            ("~/camera_info", "/gemini305/color/camera_info"),
        ],
        parameters=[{
            # The believed radius the detector gates blobs against, kept equal
            # to the one the servo law is given -- they must agree or the
            # detector accepts blobs the law then mis-ranges.
            "fruit_radius_m": fruit_r,
            # See the window derivation above. Passing these is not tuning:
            # the defaults CANNOT accept the bench scene's own fruit.
            "r_obs_min_m": r_obs_min,
            "r_obs_max_m": r_obs_max,
            # THE CAMERA'S DEPTH WINDOW, not a tuning choice: the Gemini 305's
            # operating range from gemini305.yaml (D-55). The detector's own
            # defaults (0.05 .. 3.0 m) describe no particular camera.
            "z_min_m": _cam_geo["min_range_m"],
            "z_max_m": _cam_geo["max_range_m"],
            "use_sim_time": True,
            # Depth-color timestamp sync tolerance. At low RTF the effective
            # frame period grows, so the default 0.20s becomes too tight.
            "depth_max_skew_s": float(arg("depth_max_skew_s") or "0.20"),
        }])

    # ========================== 3. THE SERVO LAW ==========================
    # INCLUDED, not reconstructed. servo.launch.py owns the law's wiring --
    # which topics carry the detections, the intrinsics and the image, and
    # which command topic and units the output goes to. Starting the Node
    # directly here duplicates all of that, and the duplicate was WRONG: it
    # omitted the remappings, so the law sat on its own unremapped private
    # `~/camera_info` and logged "waiting for camera_info on
    # /ibvs_node/camera_info" forever while the sequencer waited for a
    # convergence that could never come.
    #
    # WHERE THE INTRINSICS COME FROM: /tomato_detector/camera_info_used, the
    # detector's OWN republished intrinsics, so the two nodes cannot disagree
    # about fx/cx/cy -- a disagreement there puts a constant bias into every
    # depth-dependent term that looks exactly like a miscalibrated camera
    # (D-01).
    #
    # It starts DISABLED. The sequencer owns the enable flag: it turns the law
    # on when it wants a pre-grasp and off the moment the law converges,
    # because the last leg onto the fruit is open-loop by design.
    from visual_servo_control.active_perception import defaults as search_defaults
    import yaml
    _search_config_path = arg("active_search_config") or os.path.join(
        get_package_share_directory("visual_servo_control"), "config", "active_search.yaml")
    _search_values = search_defaults()
    with open(_search_config_path) as stream:
        _search_values.update(yaml.safe_load(stream)["/**"]["ros__parameters"])
    servo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("visual_servo_control"),
            "launch", "servo.launch.py")),
        launch_arguments={
            "law": method,
            "enabled": "false",
            "command_topic": _cmd_topic("servo"),
            "joint_rate_clamp": arg("joint_rate_clamp"),
            "joint_limit_margin_rad": arg("joint_limit_margin_rad"),
            "joint_limit_zone_rad": arg("joint_limit_zone_rad"),
            "pregrasp_jaw_dist_m": arg("pregrasp_jaw_dist_m"),
            "image_guards": arg("image_guards"),
            "radius_hold": arg("radius_hold"),
            "radius_predict": arg("radius_predict"),
            "radius_hold_min_frames": arg("radius_hold_min_frames"),
            "range_fusion": arg("range_fusion"),
            "feedforward": arg("feedforward"),
            "gain_mode": arg("gain_mode"),
            "target_retention": arg("target_retention"),
            "managed_target": "true",
            "detections": "/grasp_sequencer/target_detections",
            "input_max_age_s": str(_search_values["search_data_max_age_s"]),
            # unrounded: the detector gets fruit_r itself, and the radius hold
            # (T3.1) undoes the detector's surface->centre push with this value
            "fruit_radius_m": repr(fruit_r),
            "lambda_": arg("ibvs_lambda"),
            "damping_": arg("ibvs_damping"),
            "max_joint_rate": arg("servo_max_joint_rate"),
            "max_joint_step": arg("servo_max_joint_step"),
            "step_frac": arg("servo_step_frac"),
            "jacobian_estimator": ("" if method == "pbvs" and arg("jacobian_estimator") == "none"
                                   else arg("jacobian_estimator")),
            "jacobian_alpha": arg("jacobian_alpha"),
            "lambda_0": arg("servo_lambda_0"),
            "lambda_inf": arg("servo_lambda_inf"),
            "lambda_dot_0": arg("servo_lambda_dot_0"),
            "singularity_recovery_enabled": arg("singularity_recovery_enabled"),
            "singularity_recovery_gain": arg("singularity_recovery_gain"),
            "singularity_recovery_max_step": arg("singularity_recovery_max_step"),
            "target_stationary_px_s": arg("target_stationary_px_s"),
        }.items())

    # ======================== 4. THE PICK AND PLACE ========================
    _seq_params = {
        "active_search_enabled": flag("active_search_enabled"),
        "search_scene_sdf": _search_values["search_scene_sdf"] or (os.path.join(sim_pkg, "models",
            SG._WORLD_PLANT.get(os.path.basename(world_path or ""), SG._DEFAULT_PLANT)[0], "model.sdf") if scene == "bio" else ""),
        "search_scene_mesh_root": _search_values["search_scene_mesh_root"] or os.path.join(sim_pkg, "models"),
        "method": method,
        "servo_timeout_s": float(arg("servo_timeout_s")),
        "place_enabled": flag("place"),
        "place_jaw_xyz": PLACE_XYZ,
        "harvest_all": flag("harvest_all"),
        "max_picks": int(arg("max_picks")),
        "pick_diagnostics": flag("pick_diagnostics"),
        "grasp_verification_fix": flag("grasp_verification_fix"),
        "grasp_verify": arg("grasp_verify"),
        "grasp_wrist_gate": flag("grasp_wrist_gate"),
        "legacy_harvest_count": flag("legacy_harvest_count"),
        "detach_mode": arg("detach_mode"),
        "legacy_place_path": flag("legacy_place_path"),
        "target_retention": flag("target_retention"),
        "release_on_fail": flag("release_on_fail"),
        "grasp_gap_gate": flag("grasp_gap_gate"),
        "approach_timeout_abort": flag("approach_timeout_abort"),
        "command_topic": _cmd_topic("sequencer"),
        "joint_rate_clamp": flag("joint_rate_clamp"),
        "joint_limit_margin_rad": float(arg("joint_limit_margin_rad")),
        "transit_arrive_tol_rad": float(arg("transit_arrive_tol_rad")),
        "transit_settle_s": float(arg("transit_settle_s")),
        "joint_limit_zone_rad": float(arg("joint_limit_zone_rad")),
        "slow_whole_advance": flag("slow_whole_advance"),
        "standoff_transit": flag("standoff_transit"),
        "target_rebind": flag("target_rebind"),
        "standoff_elbow_min_rad": float(arg("standoff_elbow_min_rad")),
        "standoff_base_z_max_rad": float(arg("standoff_base_z_max_rad")),
        "standoff_camera_z_min_m": float(arg("standoff_camera_z_min_m")),
        "advance_accept_short_m": float(arg("advance_accept_short_m")),
        "place_transit_lift_m": float(arg("place_transit_lift_m")),
        "place_release_xy_tol_m": float(arg("place_release_xy_tol_m")),
        "backout_radial_completion": flag("backout_radial_completion"),
        "place_rim_approach": arg("place_rim_approach"),
        "backout_radial_lifts_m": [float(v) for v in arg("backout_radial_lifts_m").split(",") if v.strip()] or [0.0],
        "transit_planner": arg("transit_planner"),
        "transit_map_cache_dir": arg("transit_map_cache_dir"),
        "place_drop_clearance_m": float(arg("place_drop_clearance_m")),
        "place_drop_spread": flag("place_drop_spread"),
        "place_spread_raise_max_m": float(arg("place_spread_raise_max_m")),
        "place_release_confirm_max_s": float(arg("place_release_confirm_max_s")),
        "advance_target": arg("advance_target"),
        "radius_adapt": flag("radius_adapt"),
        "search_persist": flag("search_persist"),
        "transit_hold_at_end": flag("transit_hold_at_end"),
        "open_wait_always": flag("open_wait_always"),
        "grasp_radius_m": float(arg("grasp_radius_m")),
        # float(): a launch params YAML file with an embedded numpy scalar
        # (e.g. from a search over a numpy array upstream) fails to parse at
        # node startup with a cryptic rcl error, not an obvious one -- see
        # camera_reach.best_reach_fov_base's own note on the bug this
        # defends against (D-54).
        "base_x_world": float(base_x_world),
        "base_y_world": float(base_y_world),
        "base_z_world": float(base_z_world),
        "base_yaw_world": float(base_yaw_world),
        "base_reposition": flag("base_reposition"),
        # WHERE "return" GOES. The sequencer plans its return leg to home_q,
        # and its own default is the pre-D-62 nominal_q -- so without this the
        # arm would start at the derived pose and retreat to a different one,
        # back inside the canopy. _plan_to slices to [:4], so the 5-vector is
        # the right thing to pass and the wrist stays where the spawn put it.
        "home_q": _approach_q,
        # OFF, and deliberately. In the two-terminal workflow the sequencer
        # shuts the launch down when the verdict is in; here that same exit
        # would take Gazebo, RViz and the recorder with it the instant the
        # run finished, leaving nothing to look at.
        "shutdown_when_done": False,
        "start_delay_s": float(arg("settle_s")),
        "search_require_fruit_field_ready": scene == "bio",
        "use_sim_time": True,
    }
    if arg("verify_distance_m"):
        _seq_params["verify_distance_m"] = float(arg("verify_distance_m"))
    # readiness T3.5 / E4: detachment motion overrides; empty = node default
    for _a, _t in (("retreat_m", float), ("bend_pull_retreat_m", float),
                   ("bend_pull_side", int)):
        if arg(_a):
            _seq_params[_a] = _t(arg(_a))
    # Empty = keep grasp_sequencer_node's own declared defaults (0.24/0.32/
    # 0.06 -- see D-53). Only set the key when overridden, same rule as the
    # rest of this file's empty-means-default arguments.
    if arg("reach_min_m"):
        _seq_params["reach_min_m"] = float(arg("reach_min_m"))
    if arg("reach_max_m"):
        _seq_params["reach_max_m"] = float(arg("reach_max_m"))
    if arg("reach_z_abs_m"):
        _seq_params["reach_z_abs_m"] = float(arg("reach_z_abs_m"))
    # GREENHOUSE REACH FIX: Auto-expand reach_z_abs_m for greenhouse_harvest.world
    # if user didn't explicitly set it. The tomato_plant_aoc grows fruit higher
    # than the arm's default reach shell allows.
    elif os.path.basename(world_path or "") == "greenhouse_harvest.world":
        _seq_params["reach_z_abs_m"] = 0.25
    # SPEED (D-56), same empty-means-default rule as the reach shell above.
    if arg("advance_speed_mps"):
        _seq_params["advance_speed_mps"] = float(arg("advance_speed_mps"))
    if arg("approach_slow_speed_mps"):
        _seq_params["approach_slow_speed"] = float(arg("approach_slow_speed_mps"))
    if arg("plan_vmax"):
        _seq_params["plan_vmax"] = float(arg("plan_vmax"))
    # FAST PICK & PLACE (Phase 5)
    if arg("fast_mode"):
        _seq_params["fast_mode"] = flag("fast_mode")
    if arg("transit_vmax"):
        _seq_params["transit_vmax"] = float(arg("transit_vmax"))
    if arg("transit_accel"):
        _seq_params["transit_accel"] = float(arg("transit_accel"))
    if arg("return_near_next"):
        _seq_params["return_near_next"] = flag("return_near_next")
    if arg("parallel_perception"):
        _seq_params["parallel_perception"] = flag("parallel_perception")
    if arg("blend_radius_m"):
        _seq_params["blend_radius_m"] = float(arg("blend_radius_m"))
    # PICK-AND-PLACE FSM (Phase 8)
    if arg("blob_search_timeout_s"):
        _seq_params["blob_search_timeout_s"] = float(arg("blob_search_timeout_s"))
    if arg("search_step_deg"):
        _seq_params["search_step_deg"] = float(arg("search_step_deg"))
    if arg("max_search_sweeps"):
        _seq_params["max_search_sweeps"] = int(arg("max_search_sweeps"))
    if arg("bucket_frame_topic"):
        _seq_params["bucket_frame_topic"] = arg("bucket_frame_topic")
    if arg("picking_switch_radius_m"):
        _seq_params["picking_switch_radius_m"] = float(arg("picking_switch_radius_m"))
    if arg("intermediate_pose_q"):
        _aq = str(arg("intermediate_pose_q")).strip()
        if _aq:
            _seq_params["intermediate_pose_q"] = [float(v) for v in _aq.replace(";", ",").split(",")]
    if arg("fsm_log_summary"):
        _seq_params["fsm_log_summary"] = flag("fsm_log_summary")
    # Pass target_source to the sequencer (detector or oracle)
    _seq_params["target_source"] = arg("target_source")
    if arg("target_source") == "oracle":
        _seq_params["oracle_radius_min_mm"] = 1000 * r_obs_min
        _seq_params["oracle_radius_max_mm"] = 1000 * r_obs_max
    sequencer = Node(
        package="visual_servo_control", executable="grasp_sequencer_node",
        name="grasp_sequencer", output="screen",
        parameters=[_search_config_path, _seq_params])

    # ====================== 4b. TACTILE AND FORCE (Phase 4) ===============
    # Turns the simulator's raw contact points and load-cell wrench into the
    # per-pad normal force, wrist wrench and cumulative slip that MATH_SPEC
    # Part 13 defines. Separate from the recorder because it is a SENSOR
    # driver, not a logger: the slip integral in Eq. (56) is a path integral
    # and must be accumulated at the pose rate, not at whatever rate a
    # workbook happens to sample.
    tactile = Node(
        package="ua_ibvs_sim", executable="tactile_node",
        name="tactile_node", output="screen",
        parameters=[{"use_sim_time": True, "world": "ibvs_bench"}])

    # Bucket TF frames (bucket_drop, bucket_approach) relative to base_link
    bucket_tf = Node(
        package="ua_ibvs_sim", executable="bucket_tf_publisher", output="screen",
        parameters=[{"use_sim_time": True}])

    # ====================== 5. MARKERS AND RECORDING ======================
    markers = Node(
        package="harvest_eval", executable="detection_markers_node",
        name="detection_markers", output="screen",
        remappings=[
            ("~/detections", "/tomato_detector/detections"),
            ("~/camera_info", "/tomato_detector/camera_info_used"),
            ("~/goal_point", "/%s_node/goal_point" % method),
            ("~/target_point", "/grasp_sequencer/target_point"),
            ("~/fsm_state", "/grasp_sequencer/fsm_state"),
            ("~/search_sweep", "/grasp_sequencer/search_sweep"),
        ],
        parameters=[{"base_frame": "base_link", "use_sim_time": True}])

    recorder = Node(
        package="harvest_eval", executable="pipeline_recorder_node",
        name="pipeline_recorder", output="screen",
        remappings=[
            ("~/detections", "/tomato_detector/detections"),
            ("~/servo_state", "/%s_node/state" % method),
            ("~/converged", "/%s_node/converged" % method),
            ("~/stage", "/grasp_sequencer/stage"),
            ("~/result", "/grasp_sequencer/result"),
            ("~/planned_path", "/grasp_sequencer/planned_path"),
            ("~/executed_path", "/grasp_sequencer/executed_path"),
            # derived from the node's own name; this was
            # /abscission_node/events, which nothing publishes (defect #7)
            ("~/abscission", ABSC_EVENTS_TOPIC),
            # PHASE 4 SENSORS. These three were MISSING, and the failure was
            # silent in both directions: the recorder subscribed under its own
            # namespace (/pipeline_recorder/pad_force), tactile_node published
            # under its own (/tactile_node/pad_force), and nothing connected
            # the two. tactile_node logged "up ... publish=50 Hz", the
            # recorder logged nothing at all, and every grasp_contact row came
            # out TODO(measure) -- which is the correct thing to write for an
            # unmeasured value and therefore looked like an absent sensor
            # rather than an absent wire. MEASURED: run_hybrid_bio_20260903_
            # 151133, 13 force/slip/wrench columns unmeasured on a grasp
            # attempt whose geometry was recorded fine.
            #
            # NOTE THE NAME CHANGE: tactile_node publishes `~/slip`, the
            # recorder subscribes `~/pad_slip`. The remap is the only place
            # those two spellings meet.
            ("~/pad_force", "/tactile_node/pad_force"),
            ("~/pad_slip", "/tactile_node/slip"),
            ("~/wrist_wrench", "/tactile_node/wrist_wrench"),
        ],
        parameters=[{
            "method": method, "scene": scene, "arm": arg("arm"),
            "out_dir": arg("out_dir"), "use_sim_time": True,
        }])

    rviz = Node(
        package="rviz2", executable="rviz2", name="rviz2", output="screen",
        arguments=["-d", os.path.join(bringup_pkg, "rviz", "pick_place.rviz")],
        parameters=[{"use_sim_time": True}])

    # Perception and tactile observation can start with the scene. Nodes that
    # resolve the arm's controller vocabulary must wait for actual activation,
    # including the recorder. Preserve pipeline_delay_s as a minimum from launch,
    # while the sequencer still requires measured home/fruit readiness itself.
    # bringup.launch.py already starts bucket_tf_publisher (same base_frame);
    # a second one here was defect #6. Kept only for ablation.
    observers = [depth, detector, markers, tactile]
    if flag("legacy_bucket_tf_duplicate"):
        observers.append(bucket_tf)
    if flag("cmd_arbiter"):
        observers.append(Node(
            package="visual_servo_control", executable="arm_cmd_arbiter",
            output="screen",
            parameters=[{"use_sim_time": True, "output_topic": ARBITER_OUT,
                         # the images perception actually gets (T4.3 relay)
                         "image_topic": COLOR_IN,
                         "initial_owner": "home_pose",
                         "watchdog": flag("cmd_watchdog")}]))
    if arg("gain_mode") not in ("live", "replaced", "gated"):
        raise ValueError("gain_mode:=%s is not live | replaced | gated" % arg("gain_mode"))
    if arg("gain_mode") != "live" or flag("uncertainty_node"):
        # readiness T3.4: observation only; publishes ~/gain (ScheduledGain)
        # stamped with each detection's acquisition stamp. Same inputs as
        # ua_ibvs_perception's uncertainty.launch.py, against this launch's
        # detector, and the same cultivar radius as the detector and servo.
        observers.append(Node(
            package="ua_ibvs_perception", executable="uncertainty_node",
            name="uncertainty_node", output="screen",
            remappings=[
                ("~/detections", "/tomato_detector/detections"),
                ("~/camera_info", "/tomato_detector/camera_info_used"),
                ("~/depth", DEPTH_IN),
            ],
            parameters=[
                os.path.join(get_package_share_directory("ua_ibvs_perception"),
                             "config", "uncertainty.yaml"),
                {"fruit_radius_m": fruit_r, "use_sim_time": True}]))
    if _lat:
        observers.append(Node(
            package="ua_ibvs_sim", executable="image_delay_relay", output="screen",
            parameters=[{"use_sim_time": True, "seed": int(arg("seed")),
                         "inputs": ["/gemini305/color/image_raw", _depth_src]}]))
    if flag("actuator_errors"):
        observers.append(Node(
            package="ua_ibvs_sim", executable="actuator_lag", output="screen",
            parameters=[{"use_sim_time": True, "seed": int(arg("seed")),
                         "input_topic": ARBITER_OUT, "output_topic": ARM_CMD_TOPIC}]))
    if flag("disturbances"):
        _dist = {"use_sim_time": True, "seed": int(arg("seed"))}
        if world_path:
            _dist["world_file"] = world_path
        observers.append(Node(
            package="ua_ibvs_sim", executable="harvest_disturbances", output="screen",
            parameters=[_dist]))
    if flag("score_grasps") and scene == "bio":
        observers.append(Node(
            package="ua_ibvs_sim", executable="grasp_scorer", output="screen",
            parameters=[{"use_sim_time": True,
                         "base_x_world": float(base_x_world),
                         "base_y_world": float(base_y_world),
                         "base_z_world": float(base_z_world),
                         "grasp_radius_m": float(arg("grasp_radius_m")),
                         "fruit_radius_m": float(fruit_r),
                         "placement_target": arg("placement_target"),
                         "out_path": os.path.join(arg("out_dir"), "grasp_scores.jsonl")}]))
    control_clients = [home]
    if flag("record"):
        control_clients.append(recorder)
    if flag("rviz"):
        observers.append(rviz)
    gates = [after_controllers_ready(control_clients),
             after_controllers_ready([servo, sequencer], float(arg("pipeline_delay_s")))]
    # Register before including sim; a fast startup must not race the handlers.
    wall_budget = float(arg("wall_budget_s"))
    if not math.isfinite(wall_budget) or wall_budget < 0:
        raise ValueError("wall_budget_s must be finite and nonnegative")
    budget_actions = []
    if wall_budget:
        budget_actions.append(TimerAction(period=wall_budget, actions=[EmitEvent(
            event=Shutdown(reason="wall_budget_s=%.1f exhausted" % wall_budget))]))
    return budget_actions + gates + [sim] + observers


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=d, description=h)
         for n, d, h in ARGS] + [OpaqueFunction(function=_setup)])
