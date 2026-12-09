"""Spawn the plantation into Gazebo Fortress.

    ros2 launch tomato_plantation_description spawn_plantation.launch.py \
        model:=plantation_harvest

Start with the harvest scene; the perception scene has zero DOF and is much
cheaper, the full-compliance single plant is much more expensive.

`gui:=false` means "headless run" everywhere in this workspace: the simulation
server runs, no viewer window opens. That is how every timed experiment is run
-- the client costs a core and contends with the renderer.

PORTED FROM GAZEBO CLASSIC (docs/migration/ROS2_PORT.md M-11)
-------------------------------------------------------------
* `gazebo_ros/empty_world.launch` -> `ros_gz_sim/gz_sim.launch.py`, whose
  `gz_args` carries the world and the run/pause flag (`-r` runs, omitted
  pauses).
* `gazebo_ros/spawn_model -urdf -param robot_description` ->
  `ros_gz_sim/create -string <urdf>`. Fortress has no ROS parameter server to
  read the description out of, so the URDF text is passed directly -- the same
  text robot_state_publisher is given, so the two cannot diverge.
* The ROS 1 `debug_gui.launch` tuning panel is gone: it wrapped
  dynamic_reconfigure, which ROS 2 does not have. `rqt_reconfigure` talks to
  node parameters directly, so it needs no launch file of ours.
* use_sim_time is set on every node here. Under Fortress the clock comes from
  the simulator over the ros_gz_bridge; a node left on wall time silently
  timestamps its output with a different clock from the one the sim runs on.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context, *args, **kwargs):
    pkg = get_package_share_directory("tomato_plantation_description")
    model = LaunchConfiguration("model").perform(context)
    gui = LaunchConfiguration("gui").perform(context).lower() in ("1", "true")
    paused = LaunchConfiguration("paused").perform(context).lower() in ("1", "true")

    urdf_path = os.path.join(pkg, "urdf", "generated", model + ".urdf")
    if not os.path.isfile(urdf_path):
        available = sorted(
            f[:-5] for f in os.listdir(os.path.join(pkg, "urdf", "generated"))
            if f.endswith(".urdf"))
        raise RuntimeError(
            "no generated URDF for model=%r at %s. Available models: %s. "
            "Generate one with scripts/generate_plantation.py."
            % (model, urdf_path, ", ".join(available)))
    with open(urdf_path) as fh:
        desc = fh.read()

    # -r runs the simulation immediately; leaving it off starts paused, which
    # is what `paused:=true` means. -s is server-only (headless).
    gz_args = "empty.sdf"
    if not paused:
        gz_args = "-r " + gz_args
    if not gui:
        gz_args = "-s " + gz_args

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ros_gz_sim"), "launch",
            "gz_sim.launch.py")),
        launch_arguments={"gz_args": gz_args}.items())

    spawn = Node(
        package="ros_gz_sim", executable="create", output="screen",
        arguments=["-string", desc, "-name", "tomato_plantation",
                   "-allow_renaming", "true"],
        parameters=[{"use_sim_time": True}])

    rsp = Node(
        package="robot_state_publisher", executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": desc, "use_sim_time": True}])

    return [gz, spawn, rsp]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("model", default_value="plantation_harvest"),
        DeclareLaunchArgument(
            "gui", default_value="true",
            description="false = headless: simulation server only, no viewer"),
        DeclareLaunchArgument("paused", default_value="true"),
        OpaqueFunction(function=_setup),
    ])
