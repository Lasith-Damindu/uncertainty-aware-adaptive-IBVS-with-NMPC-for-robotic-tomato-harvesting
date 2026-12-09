"""Static integration against the real xacro/SDF, separate from simulation.

Requires xacro (present in a built ROS workspace). A translated base isolates
self-collision from plant clearance; it is not a new launch observation pose.
"""
from pathlib import Path

import numpy as np
import pytest

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import vs_common as V
from visual_servo_control.active_perception import configuration
from visual_servo_control.search_motion import CollisionGuard, SearchPlanner


def test_workspace_geometry_allows_safe_motion_and_refuses_folded_reference(monkeypatch):
    xacro = pytest.importorskip("xacro")
    import xacro.substitution_args as substitution
    src = Path(__file__).resolve().parents[3]
    packages = {p.parent.name: str(p.parent) for p in src.glob("*/*/package.xml")}
    monkeypatch.setattr(substitution, "_eval_find", lambda name: packages[name])
    sim = src / "sim/ua_ibvs_sim"
    xml = xacro.process_file(str(sim / "urdf/potato_arm_sim.urdf.xacro"), mappings={
        "use_mimic": "false", "use_table": "false", "base_z_world": "0.0",
        "arm_hw_interface": "velocity"}).toxml()
    config = configuration()
    guard = CollisionGuard(xml, str(sim / "models/tomato_plant_aoc/model.sdf"),
                           str(sim / "models"), [-2., 0., .38], V.JOINT_ORDER, .0405, config)
    # An isolated configuration that passes the SAME production guard.
    q = np.array([0., -2.25, 1.9, 1.1, 0.])
    planner = SearchPlanner(config, K.GRIPPER_LEN_DEFAULT, 20., guard)
    goal, reason = planner.pose(q, (0., .015, 0., 0.))
    assert goal is not None, reason
    plan, reason = planner.plan(q, goal)
    assert plan is not None, reason
    assert not np.allclose(plan[0][0], plan[0][-1])
    # Known deployment limitation, preserved rather than adding an unchecked
    # allowed-collision pair or changing the user's home pose.
    for reference in ([0., -2.0995, 2.7322, 1.3708, 0.],
                      [0., -1.9495, 2.7322, 1.0708, 0.]):
        ok, reason = guard(np.asarray(reference))
        assert not ok and "self-collision: shoulder_y_link/base_z_link" in reason
