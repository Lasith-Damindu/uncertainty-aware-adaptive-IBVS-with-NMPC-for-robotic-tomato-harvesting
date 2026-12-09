"""R2 -- alpha = 0 is the base controller, exactly.

This is what makes the residual an ABLATION FLAG rather than a different
system. DESIGN.md's rule is that a flag flip is the only difference between
two runs; if `alpha=0` were merely *close* to the baseline, the A0 row of the
ablation table would be measuring the harness as well as the controller.

Exactly means bitwise on the command, and identical trajectories over a full
episode -- including the random draws, since the environment must consume the
same randomness whether or not a policy is attached.
"""

import numpy as np

from ua_ibvs_rl import base_policy, config as cfgmod, safety
from ua_ibvs_rl.envs import AnalyticServoEnv


def test_alpha_zero_is_bitwise_the_base_command(cfg):
    base = base_policy.make_base_policy(cfg)
    proj = safety.Projector(cfg)
    K = cfgmod.image_matrix(cfg)
    rng = np.random.RandomState(0)
    lim = base_policy.limits()

    checked = 0
    # 600 draws, not 300: with the cultivar prior (27.35 mm, readiness T1.6)
    # more base commands meet the rate ceiling, where the projection may clamp,
    # so 300 draws left 17 identity frames (40 under the old 0.020 prior). The
    # sufficiency bar below is unchanged.
    for _ in range(600):
        q = lim[:, 0] + rng.rand(5) * (lim[:, 1] - lim[:, 0])
        s = np.array([rng.uniform(40, 600), rng.uniform(40, 320),
                      rng.uniform(8, 50)])
        Z = float(0.15 + 0.3 * rng.rand())
        cmd = base.compute(q, s, Z, 0.2, K)
        if not cmd.ok:
            continue
        u, _q_new, u_res, _a, rep = proj.project(q, cmd, rng.uniform(-1, 1, 5),
                                                 0.0, 0.2)
        assert np.array_equal(u_res, np.zeros(5))
        if not rep.any_clamp:
            # No gate fired, so the projection is the identity on u. When a
            # gate DOES fire it fires on the base command itself -- the rate
            # ceiling or a joint stop -- and it fires identically in both
            # arms, which is the property that matters.
            assert np.array_equal(u, np.asarray(cmd.u, float)), (
                "alpha=0 changed the base command: %r vs %r" % (u, cmd.u))
            checked += 1
    assert checked > 20, ("only %d frames exercised the identity path; the "
                          "sampler is not producing usable frames" % checked)


def test_alpha_zero_episode_matches_base_only_episode(cfg):
    """Two full episodes from the same seed: identical, step for step.

    The policy's action is drawn but not applied, so the environment's own
    random stream must be untouched by it. If it were not, every paired
    comparison in `eval_residual.py` would be comparing two different
    episodes and calling the difference an effect.
    """
    rng = np.random.RandomState(5)

    env_a = AnalyticServoEnv(cfg, seed=42)
    env_a.reset()
    traj_a = []
    for _ in range(60):
        _o, r, d, info = env_a.step(rng.uniform(-1, 1, 5), alpha=0.0)
        traj_a.append((r, info["e_norm"], info["steps"],
                       info["gt_jaw_error_m"]))
        if d:
            break

    env_b = AnalyticServoEnv(cfg, seed=42)
    env_b.reset()
    traj_b = []
    for _ in range(60):
        _o, r, d, info = env_b.step(np.zeros(5), alpha=0.0)
        traj_b.append((r, info["e_norm"], info["steps"],
                       info["gt_jaw_error_m"]))
        if d:
            break

    assert len(traj_a) == len(traj_b)
    for k, (a, b) in enumerate(zip(traj_a, traj_b)):
        assert a == b, ("step %d diverged with alpha=0: %r vs %r. The "
                        "residual arm and the base arm are not seeing the "
                        "same episode." % (k, a, b))


def test_nmpc_base_refuses_rather_than_falling_back(cfg):
    """base.kind = 'nmpc' must raise, not quietly run IBVS.

    A run labelled 'nmpc + residual' that actually produced 'ibvs + residual'
    would put a wrong row in the ablation table, and nothing downstream could
    detect it.
    """
    c = cfgmod.deep_copy(cfg)
    c["base"]["kind"] = "nmpc"
    try:
        base_policy.make_base_policy(c)
    except NotImplementedError as exc:
        assert "D-14" in str(exc) or "acados" in str(exc)
    else:
        raise AssertionError("make_base_policy('nmpc') returned a controller; "
                             "it must raise until the Phase 4a spike passes")
