"""ROS-free regression checks: python3 -m unittest discover -s docker -p 'test_*.py'."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parent


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tomato build ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.calls = self.root / "calls"
        self.underlay = self.root / "setup.bash"
        self.underlay.write_text('export ROS_DISTRO=humble\nexport AMENT_PREFIX_PATH=/underlay\n')
        for directory in ("bringup", "common", "control", "evaluation", "interfaces",
                          "learning", "perception", "sim", "ros_gz", "gz_ros2_control",
                          "ros2_control", "ros2_controllers"):
            (self.root / "src" / directory).mkdir(parents=True)
        self.executable("python3", '''#!/bin/bash
echo "verify:${AMENT_PREFIX_PATH}:${PYTHONPATH:-}" >> "$TEST_CALLS"
exit "${VERIFY_EXIT:-0}"
''')
        self.executable("colcon", '''#!/bin/bash
if [[ "$1" == list ]]; then
    echo list >> "$TEST_CALLS"
    [[ "${LIST_EXIT:-0}" == 0 ]] || exit "$LIST_EXIT"
    printf 'ua_ibvs_sim\nvisual_servo_control\n'
else
    echo build >> "$TEST_CALLS"
    printf '%s\n' "$@" > "$TEST_CALLS.args"
    [[ "${BUILD_EXIT:-0}" == 0 ]] || exit "$BUILD_EXIT"
    mkdir -p install-humble
    echo 'export TOMATO_TEST_OVERLAY=loaded' > install-humble/local_setup.bash
fi
''')
        self.env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}",
                        TOMATO_WS=str(self.root), ROS_UNDERLAY_SETUP=str(self.underlay),
                        TEST_CALLS=str(self.calls), PYTHONPATH="/stale/overlay",
                        AMENT_PREFIX_PATH="/stale/overlay")

    def executable(self, name, text):
        target = self.bin / name
        target.write_text(text)
        target.chmod(0o755)

    def run_script(self, script, *args, **env):
        return subprocess.run(["bash", str(DOCKER / script), *args],
                              env=dict(self.env, **env), text=True, capture_output=True)

    def test_build_preserves_old_install_and_excludes_partial_control_sources(self):
        old = self.root / "install" / "sentinel"
        old.parent.mkdir()
        old.write_text("old build")
        result = self.run_script("build_workspace.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(old.read_text(), "old build")
        args = Path(str(self.calls) + ".args").read_text().splitlines()
        discovered = args[args.index("--base-paths") + 1:args.index("--build-base")]
        self.assertIn("src/gz_ros2_control", discovered)
        self.assertNotIn("src", discovered)
        self.assertNotIn("src/ros2_control", discovered)
        self.assertNotIn("src/ros2_controllers", discovered)
        self.assertEqual(self.calls.read_text().splitlines(),
                         ["verify:/underlay:", "list", "build", "verify:/underlay:"])

    def test_missing_dependency_stops_before_colcon(self):
        result = self.run_script("build_workspace.sh", VERIFY_EXIT="23")
        self.assertEqual(result.returncode, 23)
        self.assertNotIn("build", self.calls.read_text())
        self.assertNotIn("list", self.calls.read_text())

    def test_discovery_failure_stops_before_build(self):
        result = self.run_script("build_workspace.sh", LIST_EXIT="24")
        self.assertEqual(result.returncode, 24)
        self.assertNotIn("build", self.calls.read_text())

    def test_build_failure_is_not_reported_as_success(self):
        result = self.run_script("build_workspace.sh", BUILD_EXIT="25")
        self.assertEqual(result.returncode, 25)
        self.assertNotIn("Build complete", result.stdout)
        self.assertEqual(self.calls.read_text().count("verify:"), 1)

    def test_missing_source_stops_before_discovery(self):
        (self.root / "src" / "ros_gz").rmdir()
        result = self.run_script("build_workspace.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing source directory", result.stderr)
        self.assertNotIn("list", self.calls.read_text())

    def test_entrypoint_resolves_built_install_and_preserves_arguments(self):
        install = self.root / "install-humble"
        install.mkdir()
        (install / "local_setup.bash").write_text('export TOMATO_TEST_OVERLAY=loaded\n')
        self.executable("ros2", '#!/bin/bash\nprintf "%s/install-humble/%s\\n" "$TOMATO_WS" "$3"\n')
        result = self.run_script("entrypoint.sh", "bash", "-c",
                                 'printf "%s\\n" "$TOMATO_TEST_OVERLAY" "$IGN_GAZEBO_RESOURCE_PATH" '
                                 '"$IGN_GAZEBO_SYSTEM_PLUGIN_PATH" "$1"', "test", "hello world")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("loaded", result.stdout)
        self.assertIn(str(install / "ua_ibvs_sim/share/ua_ibvs_sim/models"), result.stdout)
        self.assertIn(str(install / "gz_ros2_control/lib"), result.stdout)
        self.assertIn(str(install / "harvest_gazebo_plugins/lib"), result.stdout)
        self.assertTrue(result.stdout.endswith("hello world\n"))

    def test_dependency_only_entrypoint(self):
        result = self.run_script("entrypoint.sh", "bash", "-c", 'echo "$ROS_DISTRO"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "humble")

    def test_wrong_ros_distro_fails(self):
        self.underlay.write_text("export ROS_DISTRO=jazzy\n")
        result = self.run_script("entrypoint.sh", "true")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Humble underlay", result.stderr)


class DependencyCheckTests(unittest.TestCase):
    def test_missing_shared_library_fails_verification(self):
        spec = importlib.util.spec_from_file_location("verify", DOCKER / "verify_dependencies.py")
        verify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verify)
        modules = {
            "ament_index_python.packages": types.SimpleNamespace(get_package_prefix=lambda p: "/ros"),
            "controller_manager_msgs.srv": types.SimpleNamespace(
                ListControllers=types.SimpleNamespace(Request=lambda: None),
                SwitchController=types.SimpleNamespace(Request=lambda: None)),
            "rosidl_generator_py": types.SimpleNamespace(import_type_support=lambda p: None),
        }
        with patch.dict("sys.modules", modules), patch("sys.argv", ["verify"]), \
             patch.object(verify.ctypes, "CDLL", side_effect=OSError("missing dependency.so")), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(verify.main(), 1)
            self.assertIn("missing dependency.so", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
