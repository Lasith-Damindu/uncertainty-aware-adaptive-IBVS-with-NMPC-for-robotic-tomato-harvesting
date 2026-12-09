#!/usr/bin/env python3
"""Import every module of every workspace package from the INSTALL space.

WHY THIS GATE EXISTS. A syntax or import error in one node does not stop a
launch: `ros2 launch` reports `process has died [exit code 1]` and carries on,
so the world comes up, the GUI renders, the controllers activate, and the run
looks broadly fine while one node is simply absent. MEASURED during this
campaign: a mis-placed import line put `from visual_servo_core import
node_runtime as RT` INSIDE a parenthesised `from rclpy.qos import (...)` in
four files, and the sweep was started with `camera_info_node` dead in every
single combination. `python -m ast` on each file was NOT enough to catch the
rest of that class -- a file can parse and still fail to import.

It imports from the install space on purpose (the development notes: Gazebo and every node
load `install/`, not `src/`), so it also catches a stale or half-built install.
"""
import importlib
import pkgutil
import sys

PKGS = ("visual_servo_core", "potato_arm_kinematics", "ua_ibvs_sim",
        "visual_servo_control", "tomato_detector", "harvest_eval",
        "ua_ibvs_perception", "ua_ibvs_rl")


def main():
    bad, n = [], 0
    for pkg in PKGS:
        try:
            m = importlib.import_module(pkg)
        except Exception as exc:                            # noqa: BLE001
            bad.append((pkg, "%s: %s" % (type(exc).__name__, exc)))
            continue
        for _f, name, _p in pkgutil.iter_modules(m.__path__):
            full = "%s.%s" % (pkg, name)
            n += 1
            try:
                importlib.import_module(full)
            except Exception as exc:                        # noqa: BLE001
                bad.append((full, "%s: %s" % (type(exc).__name__, exc)))
    for name, why in bad:
        print("IMPORT-FAIL  %-55s %s" % (name, why))
    print("preflight: %d modules, %d failed" % (n, len(bad)))
    # Where each package was imported FROM, so a stale install is visible.
    for pkg in PKGS:
        mod = sys.modules.get(pkg)
        if mod is not None:
            print("  %-24s %s" % (pkg, getattr(mod, "__file__", "?")))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
