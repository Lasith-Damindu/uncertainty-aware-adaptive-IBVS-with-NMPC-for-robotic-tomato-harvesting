"""Put the workspace's Python packages on the path for a bare `pytest` run.

The tests import `visual_servo_core.vs_common` and `potato_arm_kinematics.arm_kin`
because the base controller does, and a base controller that runs without the
rig's constants is a different controller (see base_policy's module docstring).
Under colcon those are already importable once install/setup.bash is sourced;
under a bare `pytest test/` from a source checkout they are not, and failing
with ImportError there would make the safety tests un-runnable exactly where a
reviewer would want to run them.
"""

import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
_SRC_ROOT = os.path.dirname(os.path.dirname(_PKG))    # .../src  (via src/learning)

for p in (_PKG,
          os.path.join(_SRC_ROOT, "common", "visual_servo_core"),
          os.path.join(_SRC_ROOT, "common", "potato_arm_kinematics")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="session")
def cfg():
    from ua_ibvs_rl import config as cfgmod
    c, _sha = cfgmod.load(os.path.join(_PKG, "config", "residual_rl.yaml"))
    return c
