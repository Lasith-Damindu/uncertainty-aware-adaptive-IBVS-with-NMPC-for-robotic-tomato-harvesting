"""Launch file for mobile search behavior.

    ros2 launch ua_mobile_search mobile_search.launch.py

This starts the mobile search behavior node which:
1. Moves the plate to search poses along the row
2. Runs camera + detector from each pose
3. If no fruit detected or none reachable, moves to next pose
4. Repeats until row covered or all fruit found

Usage:
    ros2 launch ua_mobile_search mobile_search.launch.py base:=mobile
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg = get_package_share_directory('ua_mobile_search')

    config_path = os.path.join(pkg, 'config', 'mobile_search.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'config',
            default_value=config_path,
            description='Path to mobile_search.yaml config file'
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
            package='ua_mobile_search',
            executable='mobile_search_node',
            name='mobile_search_node',
            output='screen',
            parameters=[config],
            arguments=['--ros-args', '--log-level', log_level],
        ),
    ]


if __name__ == '__main__':
    generate_launch_description()