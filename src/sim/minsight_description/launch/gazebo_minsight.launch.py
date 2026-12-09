"""Gazebo Harmonic + ros_gz bridge + RViz.

    ros2 launch minsight_description gazebo_minsight.launch.py

Bridged topics:
    /minsight/image_raw   sensor_msgs/Image
    /minsight/contacts    ros_gz_interfaces/Contacts
    /minsight/wrench      geometry_msgs/Wrench
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory('minsight_description')
    ros_gz = get_package_share_directory('ros_gz_sim')

    xacro_file = os.path.join(pkg, 'urdf', 'minsight_standalone.urdf.xacro')
    world = os.path.join(pkg, 'worlds', 'tactile_bench.sdf')
    bridge_cfg = os.path.join(pkg, 'config', 'gz_bridge.yaml')
    rviz_file = os.path.join(pkg, 'rviz', 'minsight.rviz')

    robot_description = ParameterValue(Command(['xacro ', xacro_file, ' use_gazebo:=true']), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz, 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': f'-r {world}'}.items(),
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        ),
        Node(
            package='ros_gz_sim',
            executable='create',
            output='screen',
            arguments=['-topic', 'robot_description', '-name', 'minsight', '-z', '0.05'],
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            output='screen',
            parameters=[{'config_file': bridge_cfg, 'use_sim_time': True}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            output='screen',
            condition=None,
            arguments=['-d', rviz_file],
            parameters=[{'use_sim_time': True}],
        ),
    ])
