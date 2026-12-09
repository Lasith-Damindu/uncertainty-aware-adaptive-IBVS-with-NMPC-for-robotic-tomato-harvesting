"""Base controller + learned residual, in place of ibvs_node.

    ros2 launch ua_ibvs_rl residual_servo.launch.py \
        policy:=/path/to/results/r2_seed0/policy_final.ts

RUN THIS OR ibvs_node, NEVER BOTH. Two publishers on
/arm_controller/command is two controllers fighting, and the symptom looks
like an unstable gain rather than like what it is.

alpha:=0.0 is the A0 baseline arm, produced by this same node and this same
code path -- which is the point: a difference between the arms then cannot
come from the harness.

ROS 2 PORT NOTES
----------------
* The ROS 1 launch remapped camera_info to the camera driver's raw topic while the
  node's own documentation says the intrinsics must come from the detector's
  republished `camera_info_used`, so that the two nodes cannot disagree about
  fx/cx/cy (D-01). The default here is the detector's topic, which is what the
  documentation always specified.
* Its `detections` default pointed at /tomato_detector_sim_node/detections,
  but the node was named `tomato_detector_sim`, so that topic never existed.
  The detector is now `tomato_detector`, and the default matches it.
* `pkill -9 -x gzserver` before each run was a Gazebo Classic ritual. Under
  Fortress the server is `gz sim`/`ign gazebo`; see docs/RUNNING.md.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = [
        DeclareLaunchArgument(
            "policy", default_value="",
            description="TorchScript .ts or checkpoint .pt. Empty requires "
                        "base_only:=true."),
        DeclareLaunchArgument(
            "base_only", default_value="false",
            description="Deliberately run the A0 arm with no policy loaded."),
        DeclareLaunchArgument("alpha", default_value="1.0"),
        DeclareLaunchArgument(
            "config", default_value="",
            description="Override config/residual_rl.yaml. Empty = the "
                        "installed one, whose sha256 is stamped into every "
                        "ResidualState message."),
        DeclareLaunchArgument(
            "dry_run", default_value="false",
            description="Compute and publish diagnostics, command nothing."),
        DeclareLaunchArgument("enabled", default_value="false"),
        DeclareLaunchArgument("detections",
                              default_value="/tomato_detector/detections"),
        DeclareLaunchArgument("camera_info",
                              default_value="/tomato_detector/camera_info_used"),
        # SAME DEFAULTS AS servo.launch.py. The residual arm and the analytic
        # arm must not disagree about where commands go or in what units, or a
        # difference between the arms comes from the harness.
        DeclareLaunchArgument("command_topic",
                              default_value="/arm_velocity_controller/commands"),
        DeclareLaunchArgument("command_interface", default_value="velocity",
                              description="velocity | position"),
        DeclareLaunchArgument(
            "use_sim_time", default_value="true",
            description="Everything else in this pipeline runs on /clock."),
        # OFF BY DEFAULT. Logging buys an in-memory buffer that grows for the
        # whole episode and an .npz written at shutdown; a normal servo run
        # should not pay for either. Turn it on when the run exists to
        # produce training data.
        DeclareLaunchArgument(
            "log_transitions", default_value="false",
            description="Record (obs, act, rew, next_obs, done) per control "
                        "step and write them to an .npz at shutdown. The "
                        "buffer is flushed BEFORE the node is destroyed, so "
                        "the process must be stopped with SIGINT -- a "
                        "SIGKILL loses the episode."),
        DeclareLaunchArgument(
            "transition_dir", default_value="",
            description="Where the .npz lands. Empty = "
                        "~/potato_arm_runs/transitions."),
    ]

    node = Node(
        package="ua_ibvs_rl",
        executable="residual_policy_node",
        name="residual_policy_node",
        output="screen",
        parameters=[{
            "policy": ParameterValue(LaunchConfiguration("policy"), value_type=str),
            "allow_base_only": ParameterValue(
                LaunchConfiguration("base_only"), value_type=bool),
            "alpha": ParameterValue(LaunchConfiguration("alpha"), value_type=float),
            "config": ParameterValue(LaunchConfiguration("config"), value_type=str),
            "dry_run": ParameterValue(
                LaunchConfiguration("dry_run"), value_type=bool),
            "start_enabled": ParameterValue(
                LaunchConfiguration("enabled"), value_type=bool),
            "command_topic": ParameterValue(
                LaunchConfiguration("command_topic"), value_type=str),
            "command_interface": ParameterValue(
                LaunchConfiguration("command_interface"), value_type=str),
            "use_sim_time": ParameterValue(
                LaunchConfiguration("use_sim_time"), value_type=bool),
            "log_transitions": ParameterValue(
                LaunchConfiguration("log_transitions"), value_type=bool),
            "transition_dir": ParameterValue(
                LaunchConfiguration("transition_dir"), value_type=str),
        }],
        remappings=[
            ("~/detections", LaunchConfiguration("detections")),
            ("~/camera_info", LaunchConfiguration("camera_info")),
        ],
    )

    return LaunchDescription(args + [node])
