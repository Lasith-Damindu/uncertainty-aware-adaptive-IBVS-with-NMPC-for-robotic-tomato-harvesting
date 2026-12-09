"""One full experimental episode: scene, disturbances, perception, metadata.

    ros2 launch ua_ibvs_sim ibvs_bench.launch.py seed:=0
    ros2 launch ua_ibvs_sim ibvs_bench.launch.py arm:=potato_arm gui:=false

THIS LAUNCH STARTS NO CONTROLLER. It brings up the scene, the seeded
randomisation, the seeded disturbances and the perception chain, and publishes
/sim/episode_start when the arm is at its sampled start pose. A controller --
ibvs, nmpc, or the RL residual -- is launched separately and gates on that
topic. Keeping them apart is what lets one scene serve every arm of the
ablation: DESIGN.md's rule is that switches sit on the arrows, not inside the
boxes.

RUN HEADLESS FOR ANYTHING TIMED. The viewer costs a core and contends with the
renderer for the GPU, and this machine is renderer-bound at 6 Hz already.

SEED. One seed drives target placement, arm start pose, wind, occlusion and
illumination, so a (seed, sim_params.yaml) pair reproduces an episode exactly.
The seed is read from sim_params.yaml; pass sim_params:= to point at a
different condition file rather than editing the shipped one in place.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ua_ibvs_sim import gemini305 as G305


def _setup(context, *args, **kwargs):
    pkg = get_package_share_directory("ua_ibvs_sim")

    def arg(n):
        return LaunchConfiguration(n).perform(context)

    sim_params = arg("sim_params")
    world_name = arg("world_name")

    # SCENE IS PASSED THROUGH EXPLICITLY, AND IT WAS NOT UNTIL 2026-09-02.
    #
    # bringup.launch.py defaults to scene:=bio, so this launch -- named for the
    # BENCH world, defaulting world_name to "ibvs_bench", and configuring an
    # occluder and a 35 mm fruit prior that only exist there -- silently loaded
    # harvest_bench.world instead. Nothing caught it because BOTH world files
    # declare <world name="ibvs_bench">, so every service path still resolved.
    #
    # It produced two defects that looked unrelated:
    #   * harvest_bench.world has NO occluder by design (see its header), so
    #     every occlusion tick logged "Unable to update the pose for entity
    #     id:[0], name[occluder]" and the occlusion disturbance was a no-op.
    #   * the bio scene's fruit are 10.8-23.0 mm, and the 35 mm bench prior
    #     put a 1.7x-3.1x error on the radius range branch. MEASURED:
    #     stereo=0.1837 radius=0.3232 on one track, ratio 1.76, which is
    #     exactly 0.035/0.0202 for the fruit that track was on.
    scene = arg("scene")
    if scene not in ("bio", "bench"):
        raise RuntimeError("scene must be 'bio' or 'bench', not %r" % scene)

    # THE FRUIT-SIZE PRIOR IS A PROPERTY OF THE SCENE, so it is resolved here
    # rather than defaulted in ua_ibvs_perception, which cannot know which
    # world is in front of it.
    #
    # It stays an A PRIORI: the bio numbers are the POPULATION mean and spread
    # of config/fruit_anchors.yaml (18 anchors, 10.8-23.0 mm, mean 18.3 mm,
    # sd 3.5 mm), not the radius of the fruit actually being tracked. Feeding
    # per-fruit ground truth into the perception chain would delete the very
    # error EXPERIMENTS.md H5 exists to measure.
    #
    # The gate window is widened to match. GATE_RADIUS accepts a blob only when
    # R_obs = r_px*Z/fx lands inside it, and the bench window (20..50 mm)
    # refuses four of the six fruit the bio scene actually spawns.
    if scene == "bench":
        # model://tomato_plant ships one 35 mm sphere. Exact, not a population.
        fruit_r, fruit_r_sd = "0.035", "0.004"
        r_obs_min, r_obs_max = "0.020", "0.050"
    else:
        fruit_r, fruit_r_sd = "0.0183", "0.0035"
        r_obs_min, r_obs_max = "0.008", "0.030"
    common = {"use_sim_time": True}
    if sim_params:
        common["sim_params"] = sim_params

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg, "launch", "bringup.launch.py")),
        # paused MUST be false here. It was hardcoded "true", which deadlocks
        # the whole benchmark: a paused world never steps the
        # gz_ros2_control plugin, so no controller can ever ACTIVATE, so the
        # randomiser cannot drive the arm to its start pose, so it never
        # reaches the unpause it is supposed to perform. The bench then sits
        # forever with three `inactive` controllers and a law reporting
        # "waiting for joint_states".
        #
        # This is also why the failure hid for so long: check.launch.py passes
        # "false", so the 21/21 acceptance gate exercised a RUNNING world while
        # the bench -- the launch that actually produces results -- exercised a
        # paused one. Two launches disagreeing about the run state of the
        # simulator is exactly the kind of divergence that makes a green
        # acceptance suite meaningless, so it is an argument now, defaulted
        # once, in one place.
        launch_arguments={"arm": arg("arm"), "gui": arg("gui"),
                          "scene": scene, "stereo": arg("stereo"),
                          "paused": arg("paused"),
                          "gripper_type": arg("gripper_type")}.items())

    # Depth degradation sits between the simulator and every controller. The
    # controllers subscribe to image_perturbed, never the ground truth: the
    # clean stream inflates every robustness result. WHICH depth feeds it --
    # genuine stereo or the render -- follows `stereo`, through the ONE mapping
    # in ua_ibvs_sim.gemini305 (D-55).
    depth = Node(package="ua_ibvs_sim", executable="depth_perturb",
                 output="screen",
                 parameters=[dict(common, **G305.depth_perturb_params(
                     G305.stereo_enabled(arg("stereo"))))])

    randomizer = Node(
        package="ua_ibvs_sim", executable="target_randomizer", output="screen",
        parameters=[dict(common, arm=arg("arm"), world=world_name,
                         log_dir=arg("log_dir"))])

    disturb = Node(
        package="ua_ibvs_sim", executable="disturbance_manager",
        output="screen",
        parameters=[dict(common, world=world_name,
                         wind_enabled=arg("wind_enabled").lower() in ("1", "true"))])

    perception = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ua_ibvs_perception"), "launch",
            "uncertainty.launch.py")),
        launch_arguments={"detector": "true",
                          "fruit_radius_m": fruit_r,
                          "fruit_radius_sigma_m": fruit_r_sd,
                          "r_obs_min_m": r_obs_min,
                          "r_obs_max_m": r_obs_max}.items())

    # Ordering matters and is not cosmetic:
    #   the randomiser needs the controller_manager up before it can drive the
    #   arm to its start pose, and the disturbance manager must be subscribed
    #   to /sim/episode_start before the randomiser publishes it.
    #
    # THE DELAYS ARE SIZED TO THIS MACHINE, MEASURED. The world takes ~60 s of
    # wall clock to load on this Jetson (RTF 0.6-0.8, ogre2, a 640x360 RGBD
    # sensor). The first version of this file used 8/14/16 s, which were
    # guesses made before that was measured: the randomiser then raced the
    # controller_manager and the detector probed for camera_info before the
    # bridge existed, so an episode could be labelled camera_info_source =
    # synthesised purely because it started too early.
    #
    # They are launch arguments so a faster machine need not wait, and so the
    # numbers are visible rather than buried.
    t_ready = float(arg("startup_s"))

    # Fruit state machine (tracks fruit from ATTACHED to IN_BUCKET)
    fruit_sm = Node(
        package="ua_ibvs_sim", executable="fruit_state_machine", output="screen",
        parameters=[{"use_sim_time": True,
                     "config": os.path.join(pkg, "config", "fruit_physics.yaml"),
                     "world": world_name,
                     "base_frame": "base_link",
                     "bucket_frame": "bucket_link",
                     "publish_rate_hz": 50.0}])

    # Enhanced abscission node with combined failure envelope
    abscission_enhanced = Node(
        package="ua_ibvs_sim", executable="abscission_node_enhanced", output="screen",
        parameters=[{"use_sim_time": True,
                     "world": world_name,
                     "anchors": os.path.join(pkg, "config", "fruit_anchors.yaml"),
                     "physics_config": os.path.join(pkg, "config", "fruit_physics.yaml"),
                     "rate": 50.0}])

    # Arm torque monitor
    torque_monitor = Node(
        package="ua_ibvs_sim", executable="arm_torque_monitor", output="screen",
        parameters=[{"use_sim_time": True,
                     "physics_config": os.path.join(pkg, "config", "fruit_physics.yaml"),
                     "rate": 500.0}])

    # Bucket TF frames (bucket_drop, bucket_approach) relative to base_link
    bucket_tf = Node(
        package="ua_ibvs_sim", executable="bucket_tf_publisher", output="screen",
        parameters=[{"use_sim_time": True, "base_frame": "base_link"}])

    return [
        bringup,
        TimerAction(period=t_ready * 0.65, actions=[depth, disturb]),
        TimerAction(period=t_ready * 0.75, actions=[perception]),
        # LAST, and deliberately: it drives the arm to its sampled start pose
        # and only then publishes /sim/episode_start, which is the signal every
        # controller gates on. Everything that must observe the episode from
        # its first instant has to be up before this fires.
        TimerAction(period=t_ready * 1.15, actions=[randomizer]),
        # Fruit physics nodes (after world is ready)
        TimerAction(period=t_ready * 1.2, actions=[fruit_sm, abscission_enhanced, torque_monitor, bucket_tf]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="generic6r"),
        DeclareLaunchArgument(
            "scene", default_value="bench",
            description="bio | bench. DEFAULTS TO BENCH HERE, unlike "
                        "bringup.launch.py which defaults to bio: this launch's "
                        "world_name, occluder schedule and fruit-size prior all "
                        "describe the bench world, and leaving it unset made "
                        "them silently describe a world that was not loaded"),
        DeclareLaunchArgument("gui", default_value="false",
                              description="headless by default; timed runs "
                                          "must be headless"),
        DeclareLaunchArgument("sim_params", default_value="",
                              description="condition file; empty = the "
                                          "installed sim_params.yaml"),
        DeclareLaunchArgument("world_name", default_value="ibvs_bench"),
        DeclareLaunchArgument(
            "stereo", default_value="",
            description="true = genuine Gemini 305 stereo depth for perception; "
                        "empty = gemini305.yaml sim.stereo_default (D-55)"),
        DeclareLaunchArgument(
            "paused", default_value="false",
            description="start the world paused. true DEADLOCKS controller "
                        "activation -- see bringup.launch.py"),
        DeclareLaunchArgument("log_dir", default_value="~/ua_ibvs_results"),
        DeclareLaunchArgument(
            "startup_s", default_value="60.0",
            description="how long the world takes to load on THIS machine; the "
                        "other stages are scheduled as fractions of it"),
        DeclareLaunchArgument(
            "wind_enabled", default_value="false",
            description="enable Ornstein-Uhlenbeck wind disturbance (default false; "
                        "sim_params.yaml wind.enabled must also be true)"),
        DeclareLaunchArgument(
            "gripper_type", default_value="simple",
            description="simple | minsight -- simple = original prismatic fingers (default); minsight = parallel sliding tactile gripper from minsight_description"),
        OpaqueFunction(function=_setup),
    ])
