"""RViz2 only: robot_state_publisher + RViz with the Minsight display config.

    ros2 launch minsight_description view_minsight.launch.py
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command, LaunchConfiguration
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('minsight_description')
    xacro_file = os.path.join(pkg, 'urdf', 'minsight_standalone.urdf.xacro')
    rviz_file = os.path.join(pkg, 'rviz', 'minsight.rviz')

    robot_description = Command(['xacro ', xacro_file, ' use_gazebo:=false'])

    return LaunchDescription([
        DeclareLaunchArgument('rviz_config', default_value=rviz_file),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            output='screen',
            arguments=['-d', LaunchConfiguration('rviz_config')],
        ),
    ])
