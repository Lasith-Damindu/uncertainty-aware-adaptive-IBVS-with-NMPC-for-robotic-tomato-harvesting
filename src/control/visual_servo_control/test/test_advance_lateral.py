"""D-93, Eq. (66): advance_target handoff_lateral keeps the ranked depth along
the tool axis and takes only the hand-off point's offset across it."""
from types import SimpleNamespace as NS

import numpy as np

from potato_arm_kinematics import arm_kin as K
from visual_servo_control import grasp_sequencer_node as G

Q = np.array([0.1, -1.1, 1.7, 1.0, 0.0])


def _call(p_h, p_r, jaw0):
    node = NS(q=Q)
    return G.Sequencer._lateral_handoff(node, p_h, p_r, jaw0)


def test_depth_error_is_dropped_and_lateral_kept():
    a = np.asarray(K.tool_axis(Q), float)
    a /= np.linalg.norm(a)
    jaw0 = np.array([0.20, 0.02, 0.10])
    p_r = jaw0 + 0.14 * a
    side = np.cross(a, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    # the iteration-1 failure: 9.2 mm too deep, 5.2 mm to one side
    p_h = p_r + 0.0092 * a + 0.0052 * side
    p, detail = _call(p_h, p_r, jaw0)
    assert abs((p - jaw0) @ a - 0.14) < 1e-9          # ranked depth
    assert np.allclose(p - p_r, 0.0052 * side, atol=1e-9)  # lateral kept
    assert "+0.0092" in detail


def test_point_on_the_axis_is_the_ranked_point():
    a = np.asarray(K.tool_axis(Q), float)
    a /= np.linalg.norm(a)
    jaw0 = np.zeros(3)
    p_r = 0.14 * a
    p, _ = _call(p_r - 0.02 * a, p_r, jaw0)
    assert np.allclose(p, p_r, atol=1e-12)
