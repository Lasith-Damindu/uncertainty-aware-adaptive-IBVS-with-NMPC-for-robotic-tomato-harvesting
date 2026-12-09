"""Defect #19: back out of the canopy before the place transit."""
import numpy as np
import pytest

from visual_servo_control import place_path as PP


def test_backs_out_along_the_approach_to_the_clear_radius():
    jaw = np.array([0.30, 0.0, 0.03])
    a = np.array([1.0, 0.0, 0.0])                    # approached radially outward
    b = PP.backout_vector(jaw, a, 0.185, 0.027)
    assert b.tolist() == pytest.approx([-0.115, 0.0, 0.0])
    assert np.hypot(*(jaw + b)[:2]) == pytest.approx(0.185)


def test_oblique_approach_keeps_its_direction():
    jaw = np.array([0.25, 0.10, 0.03])
    a = np.array([0.8, 0.0, -0.6])
    b = PP.backout_vector(jaw, a, 0.185, 0.027)
    assert np.cross(b, -a) == pytest.approx([0, 0, 0], abs=1e-12)    # along -approach
    end = jaw + b
    assert np.hypot(end[0], end[1]) == pytest.approx(0.185, abs=0.01)


def test_already_clear_or_unknown_approach_does_nothing():
    assert not PP.backout_vector([0.15, 0.0, 0.0], [1, 0, 0], 0.185, 0.027).any()
    assert not PP.backout_vector([0.30, 0.0, 0.0], None, 0.185, 0.027).any()


def test_vertical_approach_backs_up_by_one_diameter():
    b = PP.backout_vector([0.30, 0.0, 0.0], [0, 0, -1.0], 0.185, 0.027)
    assert b.tolist() == pytest.approx([0, 0, 0.054])


def test_joint_space_descent_into_the_bucket_stays_vertical_and_in_bounds():
    """#19 last leg, at the S37 bucket (rim approach 0.10 m, drop 0.03 m above
    the bucket pose): both IK poses inside the planner bounds, and the jaw on a
    joint-space line between them stays near the vertical chord."""
    from potato_arm_kinematics import arm_kin as K
    from visual_servo_core import vs_common as V
    bucket = np.array([0.123, -0.263, 0.02])
    a, _ = K.ik_best_pitch(tuple(bucket + [0, 0, 0.10]), 0.150)
    b, _ = K.ik_best_pitch(tuple(bucket + [0, 0, 0.03]), 0.150)
    for q in (a, b):
        assert q is not None
        assert np.all(q >= V.LIMITS[:4, 0]) and np.all(q <= V.LIMITS[:4, 1])
    pa, pb = K.jaw_position(a, 0.150), K.jaw_position(b, 0.150)
    u = (pb - pa) / np.linalg.norm(pb - pa)
    for s in np.linspace(0.0, 1.0, 51):
        d = K.jaw_position(a + (b - a) * s, 0.150) - pa
        assert np.linalg.norm(d - (d @ u) * u) < 0.005


def test_radial_clear_point_keeps_azimuth_and_height():
    """D-104: the mod6 seed-1 stop (jaw at base_z's lower limit)."""
    jaw = np.array([0.0041, -0.2241, 0.2014])
    p = PP.radial_clear_point(jaw, 0.191)
    assert np.isclose(np.hypot(p[0], p[1]), 0.191)
    assert np.isclose(np.arctan2(p[1], p[0]), np.arctan2(jaw[1], jaw[0]))
    assert p[2] == jaw[2]


def test_radial_clear_point_inside_or_on_axis_is_the_jaw():
    for jaw in ([0.1, 0.05, 0.3], [0.0, 0.0, 0.4]):
        assert np.allclose(PP.radial_clear_point(jaw, 0.18), jaw)


def test_rim_approach_is_one_diameter_above_the_rim():
    """D-106: the it7 bucket (mount z 0.0, z_rim 0.110, R 0.0247): the legacy
    jaw goal 0.12 put the carried fruit's bottom below the rim plane."""
    z = PP.rim_approach_z(0.0, 0.110, 0.0247)
    assert np.isclose(z, 0.110 + 2 * 0.0247)
    assert 0.12 - 0.0247 < 0.110                 # legacy: fruit bottom below the rim
    assert z - 0.0247 - 0.0192 > 0.110           # fruit bottom above the rim at the largest measured offset
