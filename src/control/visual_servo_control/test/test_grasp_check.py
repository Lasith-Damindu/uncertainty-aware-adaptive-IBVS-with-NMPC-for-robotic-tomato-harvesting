"""Sensor-only grasp verification (readiness plan T1.1)."""
import pytest

from visual_servo_control import grasp_check as G

URDF = """<robot name="r">
  <link name="left_finger_link"><collision><geometry>
    <box size="0.008 0.006 0.030"/></geometry></collision></link>
  <joint name="gripper" type="prismatic"><limit lower="0" upper="0.0405"
    effort="6.0" velocity="0.2"/></joint>
</robot>"""

CLOSED = 0.010          # grasp_sequencer_node.CLOSED
R_PRIOR = 0.02735       # anchor meta fruit_radius_m (Bathiya)


def _thr():
    half, effort = G.finger_geometry_from_urdf(URDF, "left_finger_link", "gripper")
    return G.thresholds(CLOSED, R_PRIOR, half, effort)


def test_geometry_comes_from_the_urdf():
    half, effort = G.finger_geometry_from_urdf(URDF, "left_finger_link", "gripper")
    assert half == pytest.approx(0.003)
    assert effort == pytest.approx(6.0)


def test_thresholds_follow_the_derivation():
    gap_min, force_min = _thr()
    assert gap_min == pytest.approx(0.010 + 0.5 * (0.02735 + 0.003 - 0.010))
    assert force_min == pytest.approx(3.0)


def test_scripted_successful_grasp_is_verified():
    """Samples scripted from E0' pick 1 (fruit_00 held after the retreat):
    finger 0.0233-0.0241 m, pads 5.8-6.2 N (Report_results/T0/baseline_T0.4.md)."""
    gap_min, force_min = _thr()
    held, detail = G.sensor_grasp_verdict(
        [0.0241, 0.0236, 0.0233, 0.0236],
        [[6.2, 6.2], [6.2, 6.2], [5.81, 5.8], [5.85, 5.8]], gap_min, force_min)
    assert held, detail


def test_empty_close_is_rejected():
    gap_min, force_min = _thr()
    for use_gap in (False, True):
        held, detail = G.sensor_grasp_verdict([0.0101, 0.0100], [[0.0, 0.0]] * 2,
                                              gap_min, force_min, use_gap=use_gap)
        assert not held
        assert "finger 0.0100 m <" in detail and "weaker pad 0.00 N <" in detail


# The three grasps of the first T1.1 Gazebo check (Report_results/T1/
# T1.1_integration.md): physical truth from the abscission events.
REAL_PICK_1 = ([0.0197] * 3, [[6.2, 6.2]] * 3)      # fruit_00 detached into the jaw
REAL_PICK_3 = ([0.0178] * 3, [[5.89, 5.89]] * 3)    # fruit_04 detached into the jaw
NOT_A_PICK_2 = ([0.0114] * 3, [[6.2, 5.8]] * 3)     # fruit_05 still attached


def test_force_only_accepts_the_real_picks():
    gap_min, force_min = _thr()
    for fp, pf in (REAL_PICK_1, REAL_PICK_3):
        held, detail = G.sensor_grasp_verdict(fp, pf, gap_min, force_min)
        assert held, detail
        assert "(logged, not gating)" in detail


def test_force_only_known_cost_stem_pinch_reads_as_held():
    """Documented limitation of the force-only decision: grasp 2 reads as held."""
    gap_min, force_min = _thr()
    held, _ = G.sensor_grasp_verdict(*NOT_A_PICK_2, gap_min, force_min)
    assert held


def test_gap_gate_restores_the_former_rule():
    gap_min, force_min = _thr()
    for case in (REAL_PICK_1, REAL_PICK_3, NOT_A_PICK_2):
        held, _ = G.sensor_grasp_verdict(*case, gap_min, force_min, use_gap=True)
        assert not held


def test_one_pad_without_load_is_rejected():
    """A fruit pushed against one finger only (G1' left pad 6.29 N, right 0.003 N)."""
    gap_min, force_min = _thr()
    held, detail = G.sensor_grasp_verdict([0.0300] * 3, [[6.288, 0.003]] * 3,
                                          gap_min, force_min)
    assert not held
    assert "weaker pad 0.00 N <" in detail


def test_one_glitched_sample_does_not_decide():
    gap_min, force_min = _thr()
    held, _ = G.sensor_grasp_verdict([0.0236, 0.0100, 0.0236], [[6.0, 6.0]] * 3,
                                     gap_min, force_min)
    assert held


def test_no_samples_is_not_a_pass():
    held, detail = G.sensor_grasp_verdict([], [], 0.02, 3.0)
    assert not held and "no samples" in detail


def test_missing_link_fails_loudly():
    with pytest.raises(ValueError, match="no link"):
        G.finger_geometry_from_urdf(URDF, "nope", "gripper")


def test_force_threshold_follows_the_effort_limit():
    """With the 5.0 N actuator limit (T2.4) the derived force_min is 2.5 N."""
    urdf5 = URDF.replace('effort="6.0"', 'effort="5.0"')
    half, effort = G.finger_geometry_from_urdf(urdf5, "left_finger_link", "gripper")
    assert G.thresholds(CLOSED, R_PRIOR, half, effort)[1] == pytest.approx(2.5)


# ---- readiness T3.8: the wrist-load term ----

def test_wrist_delta_is_orientation_free():
    """The gripper's weight turned 32 deg between the windows adds nothing."""
    import math
    W = 2.0                                      # gripper weight, N
    a = math.radians(32.0)
    before = [(0.0, 0.0, -W)] * 5
    turned = [(W * math.sin(a), 0.0, -W * math.cos(a))] * 5
    assert G.wrist_load_delta(before, turned) == pytest.approx(0.0, abs=1e-12)
    # the same turn with an 85 g fruit hanging in the jaw adds its weight
    m_g = 0.085 * 9.81
    held = [(W * math.sin(a), 0.0, -W * math.cos(a) - m_g)] * 5
    assert G.wrist_load_delta(before, held) == pytest.approx(m_g, rel=0.15)


def test_wrist_term_logs_unless_gating():
    ok, detail = G.wrist_term(0.10, 0.42)
    assert ok and "(logged, not gating)" in detail and "< wrist_min 0.42" in detail
    ok, detail = G.wrist_term(0.10, 0.42, use_wrist=True)
    assert not ok
    assert G.wrist_term(0.80, 0.42, use_wrist=True)[0]
    assert G.wrist_term(None, 0.42, use_wrist=True) == (False, "wrist load: no samples")


def test_wrist_min_is_half_the_cultivar_fruit_weight():
    from visual_servo_core import cultivar
    assert cultivar.fruit_mass_kg() == pytest.approx(0.085)
