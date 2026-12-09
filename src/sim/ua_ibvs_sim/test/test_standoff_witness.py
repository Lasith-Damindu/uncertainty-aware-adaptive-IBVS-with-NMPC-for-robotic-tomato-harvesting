"""D-70: the layout's standoff reachability test."""
import numpy as np

from potato_arm_kinematics import arm_kin as K
from ua_ibvs_sim import near_arm_layout as N
from visual_servo_core import vs_common as V


def _shell_points(n=40):
    xyz, _ = N.sample_volume(20000, 3)
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    return xyz[(r >= 0.24) & (r <= 0.32) & (np.abs(xyz[:, 2]) <= 0.06)][:n]


def test_witness_poses_are_consistent_and_inside_margin():
    margin = 0.1
    found = 0
    for p in _shell_points():
        w = N.standoff_witness(p, 0.08, margin)
        if w is None:
            continue
        found += 1
        qg, qs, sd = w
        assert np.linalg.norm(K.jaw_position(qg) - p) < 1e-6
        ps = p - 0.08 * K.tool_axis(qg)
        assert np.linalg.norm(K.jaw_position(qs) - ps) < 1e-6
        for q in (qg, qs):
            assert np.all(q >= V.LIMITS[:4, 0] + margin - 1e-9)
            assert np.all(q <= V.LIMITS[:4, 1] - margin + 1e-9)
    assert found > 0


def test_longer_standoff_is_never_easier():
    pts = _shell_points()
    short = sum(N.standoff_witness(p, 0.065, 0.27) is not None for p in pts)
    long_ = sum(N.standoff_witness(p, 0.14, 0.27) is not None for p in pts)
    assert long_ <= short
