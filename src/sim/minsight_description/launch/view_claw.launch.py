"""RViz only: the parallel sliding tactile gripper with a finger slider.

    ros2 launch minsight_description view_claw.launch.py
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('minsight_description')
    xacro_file = os.path.join(pkg, 'urdf', 'claw_standalone.urdf.xacro')
    rviz_file = os.path.join(pkg, 'rviz', 'claw.rviz')

    robot_description = Command(['xacro ', xacro_file, ' use_gazebo:=false'])

    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             output='screen', parameters=[{'robot_description': robot_description}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
             output='screen'),
        Node(package='rviz2', executable='rviz2', output='screen',
             arguments=['-d', rviz_file]),
    ])
