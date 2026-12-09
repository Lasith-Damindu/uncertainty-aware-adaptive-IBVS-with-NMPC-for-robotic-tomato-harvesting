#!/usr/bin/env python3
"""Reject ROS 1 packages, including ignored packages, before a ROS 2 build."""
import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROS1_DEPENDENCIES = {
    "catkin", "roscpp", "rospy", "roslaunch", "rosmaster", "rostest",
    "rosserial", "rosserial_python", "dynamic_reconfigure",
    "message_generation", "message_runtime", "gazebo_ros_link_attacher",
}
# Generated trees are not source; COLCON_IGNORE is deliberately NOT excluded.
GENERATED = {".git", "build", "install", "log", "__pycache__",
             ".stale_nested_ws_bak", ".pytest_cache"}

def inspect(root):
    packages, failures = [], []
    for directory, children, files in os.walk(root):
        children[:] = sorted(n for n in children if n not in GENERATED)
        if "package.xml" not in files:
            continue
        path = Path(directory) / "package.xml"
        try:
            xml = ET.parse(path).getroot()
        except (ET.ParseError, OSError) as exc:
            failures.append(f"{path}: invalid manifest: {exc}")
            continue
        name = xml.findtext("name", default=str(path))
        build_type = xml.findtext("export/build_type", default="catkin")
        dependencies = {n.text.strip() for n in xml
                        if n.tag.endswith("depend") and n.text}
        unsupported = sorted(dependencies & ROS1_DEPENDENCIES)
        if build_type not in {"ament_cmake", "ament_python", "cmake"}:
            failures.append(f"{path}: unsupported build type {build_type}")
        if unsupported:
            failures.append(f"{path}: ROS 1 dependencies: {', '.join(unsupported)}")
        packages.append((name, build_type))
    return packages, failures

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    packages, failures = inspect(args.workspace)
    if not packages:
        failures.append(f"{args.workspace}: no package manifests found")
    for name, build_type in sorted(packages):
        print(f"{name}: {build_type}")
    for failure in failures:
        print(f"ERROR: {failure}")
    print(f"Checked {len(packages)} source manifests; {len(failures)} failures.")
    return int(bool(failures))

if __name__ == "__main__":
    raise SystemExit(main())
