"""Gazebo Harmonic: parallel sliding tactile gripper, gz_ros2_control gripper
action, both blade sensors bridged.

    ros2 launch minsight_description gazebo_claw.launch.py

Close on an object:
    ros2 action send_goal /claw_controller/gripper_cmd \
        control_msgs/action/GripperCommand "{command: {position: 0.008, max_effort: 25.0}}"

    position is the DRIVEN finger travel in metres (0 = pads closed, 0.030 = 60 mm gap).
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory('minsight_description')
    ros_gz = get_package_share_directory('ros_gz_sim')

    xacro_file = os.path.join(pkg, 'urdf', 'claw_standalone.urdf.xacro')
    world = os.path.join(pkg, 'worlds', 'tactile_bench.sdf')
    bridge_cfg = os.path.join(pkg, 'config', 'gz_bridge_claw.yaml')
    rviz_file = os.path.join(pkg, 'rviz', 'claw.rviz')

    robot_description = ParameterValue(Command(['xacro ', xacro_file, ' use_gazebo:=true']), value_type=str)

    spawn = Node(package='ros_gz_sim', executable='create', output='screen',
                 arguments=['-topic', 'robot_description', '-name', 'slide_tactile_gripper', '-z', '0.05'])

    jsb = Node(package='controller_manager', executable='spawner', output='screen',
               arguments=['joint_state_broadcaster'])
    claw = Node(package='controller_manager', executable='spawner', output='screen',
                arguments=['claw_controller'])

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz, 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': f'-r {world}'}.items()),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description, 'use_sim_time': True}]),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb])),
        RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[claw])),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': bridge_cfg, 'use_sim_time': True}]),
        Node(package='rviz2', executable='rviz2', output='screen',
             arguments=['-d', rviz_file], parameters=[{'use_sim_time': True}]),
    ])
