"""Regression checks for the ROS 2-only source and build entry points."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "scripts"
spec = importlib.util.spec_from_file_location(
    "workspace_audit", SCRIPTS / "check_ros2_workspace.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def manifest(path, build_type="ament_cmake", dependency="rclcpp"):
    path.mkdir(parents=True)
    (path / "package.xml").write_text(
        f"<package><name>example</name><depend>{dependency}</depend>"
        f"<export><build_type>{build_type}</build_type></export></package>")


def test_all_project_packages_are_ros2():
    packages, errors = audit.inspect(ROOT)
    assert packages
    assert not errors
    assert not (ROOT / "legacy_ros1").exists()


def test_ignored_catkin_package_still_rejected(tmp_path):
    manifest(tmp_path / "old", "catkin", "rospy")
    (tmp_path / "old/COLCON_IGNORE").touch()
    _, errors = audit.inspect(tmp_path)
    assert len(errors) == 2


def test_ament_package_cannot_depend_on_ros1_runtime(tmp_path):
    manifest(tmp_path / "new", dependency="roscpp")
    _, errors = audit.inspect(tmp_path)
    assert len(errors) == 1
    assert "ROS 1 dependencies" in errors[0]


def test_ros2_manifest_parser_dependency_is_allowed(tmp_path):
    manifest(tmp_path / "new", dependency="python3-catkin-pkg")
    packages, errors = audit.inspect(tmp_path)
    assert len(packages) == 1
    assert errors == []


def test_generated_build_outputs_are_not_source(tmp_path):
    manifest(tmp_path / "build/old", "catkin", "rospy")
    manifest(tmp_path / "src/new")
    packages, errors = audit.inspect(tmp_path)
    assert len(packages) == 1
    assert not errors


def test_invalid_manifest_rejected(tmp_path):
    (tmp_path / "package.xml").write_text("<package>")
    assert audit.inspect(tmp_path)[1]


@pytest.mark.parametrize("setting", [
    {"ROS_VERSION": "1"}, {"ROS_DISTRO": "noetic"},
    {"ROS_PACKAGE_PATH": "/old/src"},
    {"CMAKE_PREFIX_PATH": "/old/devel:/opt/ros/humble"},
    {"PYTHONPATH": "/opt/ros/noetic/lib/python3/dist-packages"},
])
def test_setup_refuses_mixed_environment_before_sourcing(setting):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROS_")}
    env.update(setting)
    result = subprocess.run(
        ["bash", "-c", 'source "$1"', "test", str(ROOT / "setup_env.sh")],
        env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "clean" in result.stderr
    assert "missing" not in result.stderr  # reject ROS 1 even if Humble absent


@pytest.mark.parametrize("name", [
    "inject_sdf_materials.py", "condition_sdf_inertia.py", "make_single_plant.py",
])
def test_relocated_generation_utilities_run_without_ros(name):
    result = subprocess.run(
        [sys.executable, str(ROOT / "src/sim/ua_ibvs_sim/scripts" / name), "--help"],
        text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_classic_backend_rejected_before_generating_scene(tmp_path):
    generator = ROOT / "src/sim/tomato_plantation_description/scripts/generate_plantation.py"
    result = subprocess.run(
        [sys.executable, str(generator), "--sim-backend", "classic"],
        cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
    assert not list(tmp_path.iterdir())
