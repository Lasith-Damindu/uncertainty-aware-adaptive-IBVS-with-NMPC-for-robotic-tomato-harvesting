"""Launch file for plate pose optimizer.

    ros2 launch ua_plate_optimizer plate_optimizer.launch.py

This starts the plate pose optimizer node which:
1. Receives fruit map from mobile_search
2. Computes optimal plate poses for picking fruits
3. Outputs ordered sequence of plate poses
4. Publishes next target for mobile_base to execute

Usage:
    ros2 launch ua_plate_optimizer plate_optimizer.launch.py
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg = get_package_share_directory('ua_plate_optimizer')

    config_path = os.path.join(pkg, 'config', 'plate_optimizer.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'config',
            default_value=config_path,
            description='Path to plate_optimizer.yaml config file'
        ),
        DeclareLaunchArgument(
            'log_level',
            default_value='INFO',
            description='Log level'
        ),
        OpaqueFunction(function=_setup_launch),
    ])


def _setup_launch(context, *args, **kwargs):
    config = LaunchConfiguration('config').perform(context)
    log_level = LaunchConfiguration('log_level').perform(context)

    return [
        Node(
            package='ua_plate_optimizer',
            executable='plate_optimizer_node',
            name='plate_optimizer_node',
            output='screen',
            parameters=[config],
            arguments=['--ros-args', '--log-level', log_level],
        ),
    ]


if __name__ == '__main__':
    generate_launch_description()