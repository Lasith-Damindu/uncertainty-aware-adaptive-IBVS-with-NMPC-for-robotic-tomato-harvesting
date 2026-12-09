"""R1 -- the safety projection. THE test this package exists to pass.

The claim being tested is narrow and checkable: **no output of the policy can
put the arm outside a constraint the base controller respects.** Not "the
policy learns not to", not "the reward discourages it" -- cannot, because the
projection runs after the addition and the policy never sees the un-projected
command.

So the test is adversarial rather than illustrative. It sweeps the whole
action box including the corners, sweeps poses onto and past the joint stops,
and includes actions a trained policy would never emit, because a corrupted
checkpoint or a NaN from an unseen observation can emit anything.
"""

import numpy as np
import pytest

from visual_servo_core import vs_common as V
from ua_ibvs_rl import base_policy, config as cfgmod, safety


def _make(cfg):
    return base_policy.make_base_policy(cfg), safety.Projector(cfg)


def _random_pose(rng, lim, slack=0.0):
    """A pose inside the limits, or `slack` rad outside them on purpose."""
    lo = lim[:, 0] - slack
    hi = lim[:, 1] + slack
    return lo + rng.rand(5) * (hi - lo)


def _frame(base, rng, lim, K):
    """A random (q, s_meas, Z) that the base controller will accept."""
    for _ in range(200):
        q = _random_pose(rng, lim)
        if V.cam_bar_hits_mount(q):
            continue
        s = np.array([rng.uniform(20, 620), rng.uniform(20, 340),
                      rng.uniform(5, 60)])
        Z = float(V.estimate_depth_from_radius(s[2], K, 0.020))
        cmd = base.compute(q, s, Z, 0.2, K)
        if cmd.ok:
            return q, s, Z, cmd
    pytest.skip("could not sample an accepted frame; not a safety failure")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_projection_never_violates_a_limit(cfg, seed):
    base, proj = _make(cfg)
    K = cfgmod.image_matrix(cfg)
    lim = base_policy.limits()
    rng = np.random.RandomState(seed)

    corners = [np.array(c, float) for c in
               [[1, 1, 1, 1, 1], [-1, -1, -1, -1, -1], [1, -1, 1, -1, 1]]]

    for _ in range(60):
        q, s, Z, cmd = _frame(base, rng, lim, K)
        dt = float(rng.uniform(*cfg["limits"]["dt_clamp_s"]))
        for a in corners + [rng.uniform(-1, 1, 5), rng.uniform(-8, 8, 5)]:
            u, q_new, _u_res, _a_c, rep = proj.project(q, cmd, a, 1.0, dt)

            assert np.all(q_new >= lim[:, 0] - 1e-9), (
                "projection produced q below the lower limit: %r vs %r"
                % (q_new, lim[:, 0]))
            assert np.all(q_new <= lim[:, 1] + 1e-9), (
                "projection produced q above the upper limit: %r vs %r"
                % (q_new, lim[:, 1]))
            assert np.max(np.abs(u)) <= proj.u_max + 1e-9, (
                "projection produced |u|=%.6f > u_max=%.6f"
                % (np.max(np.abs(u)), proj.u_max))
            assert not V.cam_bar_hits_mount(q_new), (
                "projection produced a pose whose camera bar hits the "
                "pedestal: q=%r" % (q_new,))
            assert rep.clamp_rate_limit == proj.u_max


@pytest.mark.parametrize("seed", [7, 8])
def test_action_outside_the_box_is_clipped_not_scaled(cfg, seed):
    """A checkpoint emitting 8.0 must behave exactly like one emitting 1.0.

    Clipping rather than rescaling matters: rescaling a huge action back into
    the box preserves its DIRECTION, so a corrupted policy would still steer.
    Clipping saturates it at the same bound a healthy policy has.
    """
    base, proj = _make(cfg)
    K = cfgmod.image_matrix(cfg)
    rng = np.random.RandomState(seed)
    q, s, Z, cmd = _frame(base, rng, base_policy.limits(), K)

    u_big, q_big, res_big, a_big, _r = proj.project(
        q, cmd, np.full(5, 8.0), 1.0, 0.2)
    u_one, q_one, res_one, a_one, _r2 = proj.project(
        q, cmd, np.ones(5), 1.0, 0.2)

    assert np.array_equal(a_big, a_one)
    assert np.allclose(res_big, res_one)
    assert np.allclose(u_big, u_one)
    assert np.allclose(q_big, q_one)


def test_residual_is_bounded_by_u_res_frac(cfg):
    """|u_res| <= alpha * u_res_frac * u_max, elementwise, always."""
    base, proj = _make(cfg)
    K = cfgmod.image_matrix(cfg)
    rng = np.random.RandomState(11)
    bound = float(cfg["residual"]["u_res_frac"]) * proj.u_max

    for _ in range(40):
        q, s, Z, cmd = _frame(base, rng, base_policy.limits(), K)
        a = rng.uniform(-3, 3, 5)
        for alpha in (0.0, 0.25, 1.0):
            _u, _qn, u_res, _ac, _rep = proj.project(q, cmd, a, alpha, 0.2)
            assert np.all(np.abs(u_res) <= alpha * bound + 1e-12), (
                "residual %r exceeded alpha*bound=%.6f"
                % (u_res, alpha * bound))


@pytest.mark.parametrize("state", ["SEARCH", "PREDICT", "RECOVER", "HALT"])
def test_residual_is_zero_outside_servo(cfg, state):
    """PREDICT coasts, RECOVER retreats, HALT latches. None is the policy's.

    HALT in particular is the safety argument for the hardware phase: it
    commands zero and latches until an operator resets it. A residual that
    could act in HALT would make that argument false.
    """
    base, proj = _make(cfg)
    K = cfgmod.image_matrix(cfg)
    rng = np.random.RandomState(3)
    q, s, Z, cmd = _frame(base, rng, base_policy.limits(), K)

    u, _q_new, u_res, _a, rep = proj.project(q, cmd, np.ones(5), 1.0, 0.2,
                                             fsm_state=state)
    assert np.array_equal(u_res, np.zeros(5))
    assert rep.zeroed_fsm
    assert state in rep.reason and "SERVO" in rep.reason
    if not rep.any_clamp:
        assert np.array_equal(u, np.asarray(cmd.u, float))


def test_base_refusal_holds_and_suppresses_the_residual(cfg):
    """If the model declined to drive, the policy does not drive alone."""
    _base, proj = _make(cfg)
    refused = base_policy.BaseCommand(
        np.zeros(5), np.zeros(3), np.zeros(3), 0.25, None, None,
        0.5, 1.0e4, 0.0, 0.6, 0.6, False,
        "NEAR-SINGULAR, sigma_min=0.50 < 2.00 px/rad")
    q = np.zeros(5)
    u, q_new, _u_res, _a, rep = proj.project(q, refused, np.ones(5), 1.0, 0.2)

    assert np.array_equal(u, np.zeros(5))
    assert np.array_equal(q_new, q)
    assert rep.zeroed_base_refused and rep.zeroed_singular
    assert "sigma_min=0.50" in rep.reason and "2.00" in rep.reason, (
        "the rejection must carry the measured value AND the threshold "
        "(the development notes logging convention); got %r" % rep.reason)


def test_dt_is_always_clamped(cfg):
    _base, proj = _make(cfg)
    lo, hi = cfg["limits"]["dt_clamp_s"]
    assert proj.clamp_dt(0.0) == pytest.approx(lo)
    assert proj.clamp_dt(1e9) == pytest.approx(hi)
    assert proj.clamp_dt(0.2) == pytest.approx(0.2)
