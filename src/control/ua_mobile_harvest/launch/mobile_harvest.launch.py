"""Launch file for complete mobile harvesting pipeline.

    ros2 launch ua_mobile_harvest mobile_harvest.launch.py

This starts the complete mobile harvesting pipeline:
SEARCH -> SELECT_POSE -> MOVE_PLATE -> PICK -> DEPOSIT -> DONE

It includes:
- ua_mobile_search: find fruit by moving plate
- ua_plate_optimizer: choose optimal plate poses
- visual_servo_control (hybrid/ibvs/pbvs): servo to fruit
- grasp_sequencer: execute pick and place
- home_pose_node: return to home between picks

Usage:
    ros2 launch ua_mobile_harvest mobile_harvest.launch.py base:=mobile
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import os

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg = get_package_share_directory('ua_mobile_harvest')
    ua_ibvs_pkg = get_package_share_directory('ua_ibvs_sim')
    visual_servo_pkg = get_package_share_directory('visual_servo_control')

    config_path = os.path.join(pkg, 'config', 'mobile_harvest.yaml')

    return LaunchDescription([
        # Base mode argument (fixed/mobile)
        DeclareLaunchArgument(
            'base',
            default_value='mobile',
            description='fixed | mobile -- fixed = weld base_mount to world (original); mobile = holonomic plate carries arm + bucket'
        ),
        DeclareLaunchArgument(
            'config',
            default_value=config_path,
            description='Path to mobile_harvest.yaml config file'
        ),
        DeclareLaunchArgument(
            'log_level',
            default_value='INFO',
            description='Log level'
        ),
        DeclareLaunchArgument(
            'scene',
            default_value='bio',
            description='bio | bench -- scene type'
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='true',
            description='Gazebo client window'
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='RViz on the pipeline topics'
        ),
        DeclareLaunchArgument(
            'record',
            default_value='true',
            description='Write the run workbook'
        ),
        OpaqueFunction(function=_setup_launch),
    ])


def _setup_launch(context, *args, **kwargs):
    base = LaunchConfiguration('base').perform(context)
    scene = LaunchConfiguration('scene').perform(context)
    gui = LaunchConfiguration('gui').perform(context)
    rviz = LaunchConfiguration('rviz').perform(context)
    record = LaunchConfiguration('record').perform(context)
    log_level = LaunchConfiguration('log_level').perform(context)

    pkg = get_package_share_directory('ua_mobile_harvest')
    ua_ibvs_pkg = get_package_share_directory('ua_ibvs_sim')
    visual_servo_pkg = get_package_share_directory('visual_servo_control')
    config_path = os.path.join(pkg, 'config', 'mobile_harvest.yaml')

    # Include bringup (Gazebo + arm + controllers)
    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ua_ibvs_sim'), 'launch', 'bringup.launch.py')),
        launch_arguments={
            "base": base,
            "scene": scene,
            "gui": gui,
            "rviz": rviz,
            "record": record,
        }.items()
    )

    # Mobile search node
    mobile_search = Node(
        package='ua_mobile_search',
        executable='mobile_search_node',
        name='mobile_search_node',
        output='screen',
        parameters=[config_path],
        arguments=['--ros-args', '--log-level', log_level],
    )

    # Plate optimizer node
    plate_optimizer = Node(
        package='ua_plate_optimizer',
        executable='plate_optimizer_node',
        name='plate_optimizer_node',
        output='screen',
        parameters=[os.path.join(get_package_share_directory('ua_plate_optimizer'), 'config', 'plate_optimizer.yaml')],
        arguments=['--ros-args', '--log-level', log_level],
    )

    # Main harvest orchestrator
    harvest = Node(
        package='ua_mobile_harvest',
        executable='mobile_harvest_node',
        name='mobile_harvest_node',
        output='screen',
        parameters=[config_path],
        arguments=['--ros-args', '--log-level', log_level],
    )

    # Servo law (hybrid by default)
    servo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            visual_servo_pkg, 'launch', 'servo.launch.py')),
        launch_arguments={
            "law": "hybrid",
            "enabled": "false",
            "managed_target": "true",
            "command_topic": "/arm_velocity_controller/commands",
            "command_interface": "velocity",
        }.items()
    )

    # Grasp sequencer (handles pick + place)
    grasp_sequencer = Node(
        package='visual_servo_control',
        executable='grasp_sequencer_node',
        name='grasp_sequencer',
        output='screen',
        parameters=[{
            'use_sim_time': True,
        }],
        remappings=[
            ('~/detections', '/grasp_sequencer/target_detections'),
            ('~/command', '/arm_velocity_controller/commands'),
        ],
        arguments=['--ros-args', '--log-level', log_level],
    )

    # Home pose node
    home_pose = Node(
        package='visual_servo_control',
        executable='home_pose_node',
        name='home_pose',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'home': [0.0, -2.0995, 2.7322, 1.3708, 0.0],
            'command_topic': '/arm_velocity_controller/commands',
            'command_interface': 'velocity',
        }],
        arguments=['--ros-args', '--log-level', log_level],
    )

    # Environment variables
    env_ign_resource = SetEnvironmentVariable(
        name='IGN_GAZEBO_RESOURCE_PATH',
        value=":".join([
            os.path.join(get_package_share_directory('ua_ibvs_sim'), 'models'),
            os.path.join(get_package_share_directory('potato_arm_description'), 'share'),
            os.path.join(get_package_share_directory('tomato_plantation_description'), 'share'),
            os.environ.get('IGN_GAZEBO_RESOURCE_PATH', ''),
        ])
    )
    env_ign_plugin = SetEnvironmentVariable(
        name='IGN_GAZEBO_SYSTEM_PLUGIN_PATH',
        value=os.path.join(get_package_share_directory('gz_ros2_control'), 'lib')
    )

    return [
        env_ign_resource,
        env_ign_plugin,
        bringup,
        mobile_search,
        plate_optimizer,
        harvest,
        servo,
        grasp_sequencer,
        home_pose,
    ]


if __name__ == '__main__':
    generate_launch_description()