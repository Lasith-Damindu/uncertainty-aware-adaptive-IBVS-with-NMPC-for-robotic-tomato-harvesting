#!/usr/bin/env python3
"""Fail the image build if control messages or controller plugins cannot load."""
import argparse
import ctypes
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", action="store_true")
    args = parser.parse_args()
    try:
        from ament_index_python.packages import get_package_prefix
        from controller_manager_msgs.srv import ListControllers, SwitchController
        from rosidl_generator_py import import_type_support

        # Catch copied installations with missing/wrong-architecture .so files.
        import_type_support("controller_manager_msgs")
        ListControllers.Request()
        SwitchController.Request()
        packages = [
            "controller_manager", "controller_manager_msgs", "controller_interface",
            "hardware_interface", "control_msgs", "realtime_tools",
            "generate_parameter_library", "joint_state_broadcaster",
            "forward_command_controller", "velocity_controllers", "position_controllers",
            "effort_controllers", "gripper_controllers",
        ]
        libraries = {
            "joint_state_broadcaster": ["libjoint_state_broadcaster.so"],
            "velocity_controllers": ["libvelocity_controllers.so"],
        }
        if args.workspace:
            packages += ["gz_ros2_control", "ros_gz_bridge", "ros_gz_sim", "ua_ibvs_sim"]
            libraries["gz_ros2_control"] = [
                "libgz_ros2_control-system.so", "libign_ros2_control-system.so",
                "libgz_hardware_plugins.so",
            ]
        for package in packages:
            prefix = Path(get_package_prefix(package))
            for library in libraries.get(package, []):
                ctypes.CDLL(str(prefix / "lib" / library))
            print(f"OK: {package} ({prefix})")
    except (ImportError, LookupError, OSError, RuntimeError) as exc:
        print(f"ERROR: incomplete Humble dependencies: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
