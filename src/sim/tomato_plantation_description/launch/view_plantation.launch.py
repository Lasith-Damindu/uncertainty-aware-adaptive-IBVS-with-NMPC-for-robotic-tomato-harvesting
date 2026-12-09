#!/usr/bin/env python3
"""ROS 2 (Humble) RViz preview.

  ros2 launch tomato_plantation_description view_plantation.launch.py \
      model:=plantation_harvest
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context, *a, **k):
    pkg = get_package_share_directory('tomato_plantation_description')
    model = LaunchConfiguration('model').perform(context)
    path = os.path.join(pkg, 'urdf', 'generated', model + '.urdf')
    with open(path) as fh:
        desc = fh.read()
    return [
        Node(package='robot_state_publisher',
             executable='robot_state_publisher',
             parameters=[{'robot_description': desc}]),
        Node(package='joint_state_publisher_gui',
             executable='joint_state_publisher_gui'),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', os.path.join(pkg, 'launch', 'plantation.rviz')]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model', default_value='plantation_harvest'),
        OpaqueFunction(function=_setup),
    ])
