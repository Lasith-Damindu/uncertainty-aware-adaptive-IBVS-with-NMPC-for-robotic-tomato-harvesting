"""D-68 / MATH_SPEC Eq. (15a)+(15b): the limit-aware servo inverse."""
import numpy as np

from visual_servo_core import vs_common as V

LIM = np.array([[-1.0, 1.0]] * 5)


def test_weights_free_joint_is_one():
    w = V.limit_weights([0.0] * 5, [0.1] * 5, 0.02, 0.25, LIM)
    assert np.allclose(w, 1.0)


def test_weights_fade_toward_limit_only():
    q = [0.9, 0.9, -0.9, 0.0, 0.0]
    dq = [0.1, -0.1, -0.1, 0.0, 0.1]
    w = V.limit_weights(q, dq, 0.02, 0.25, LIM)
    # joint 0 heads into +1: gap 1 - 0.02 - 0.9 = 0.08 -> 0.32
    assert np.isclose(w[0], 0.08 / 0.25)
    assert w[1] == 1.0          # moving away from its limit
    assert np.isclose(w[2], 0.08 / 0.25)
    assert w[3] == 1.0          # not moving


def test_weight_zero_inside_margin():
    w = V.limit_weights([0.99] * 5, [0.1] * 5, 0.02, 0.25, LIM)
    assert np.allclose(w, 0.0)


def test_zone_zero_is_plain_damped_pinv():
    J = np.random.default_rng(0).normal(size=(3, 5))
    rhs = np.array([0.1, -0.2, 0.05])
    Jp, w = V.limit_avoiding_pinv(J, rhs, [0.99] * 5, 0.01, 0.02, 0.0, LIM)
    assert np.allclose(Jp, V.damped_pinv(J, 0.01))
    assert np.allclose(w, 1.0)


def test_blocked_joint_does_not_move_and_task_still_met():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(3, 5))
    rhs = np.array([0.02, -0.01, 0.015])
    dq0 = V.damped_pinv(J, 1e-4) @ rhs
    i = int(np.argmax(np.abs(dq0)))
    q = np.zeros(5)
    q[i] = (1.0 - 0.02) * np.sign(dq0[i])       # at limit - margin, heading in
    Jp, w = V.limit_avoiding_pinv(J, rhs, q, 1e-4, 0.02, 0.25, LIM)
    dq = Jp @ rhs
    assert w[i] == 0.0
    assert abs(dq[i]) < 1e-12
    assert np.allclose(J @ dq, rhs, atol=1e-6)   # 4 free joints span the 3-D task


def test_standoff_witness_puts_fruit_on_goal_ray_and_prefers_short_travel():
    from potato_arm_kinematics import arm_kin as K
    p = np.array([0.33, 0.0, 0.02])
    w = V.standoff_witness(p, 0.10, 0.05)
    assert w is not None
    qg, qs, _ = w
    assert np.linalg.norm(K.jaw_position(qs) + 0.10 * K.tool_axis(qs) - p) < 1e-6
    # preferring a pose near qs returns qs's branch (zero travel)
    w2 = V.standoff_witness(p, 0.10, 0.05, prefer_q=qs)
    assert np.max(np.abs(w2[1] - qs)) < 1e-9
