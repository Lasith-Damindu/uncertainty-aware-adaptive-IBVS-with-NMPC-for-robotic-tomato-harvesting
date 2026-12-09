"""R3 -- the environment is reproducible from a seed, and only from a seed.

`EXPERIMENTS.md` requires fixed seeds, versioned configs and a git SHA in
every result file. That is only worth anything if the same seed really does
reproduce the same episode: an environment with a hidden source of randomness
produces a results table nobody can regenerate, and the failure is invisible
until someone tries.

Both directions are tested. Same seed -> identical. Different seed ->
different, because an environment that ignores its seed would pass the first
test perfectly.
"""

import numpy as np
import pytest

from ua_ibvs_rl.envs import AnalyticServoEnv, VectorAnalyticEnv


def _rollout(cfg, seed, n=40, actions=None):
    env = AnalyticServoEnv(cfg, seed=seed)
    obs = env.reset()
    out = [obs.copy()]
    rews = []
    for k in range(n):
        a = np.zeros(5) if actions is None else actions[k]
        obs, r, d, _i = env.step(a, alpha=1.0)
        out.append(obs.copy())
        rews.append(r)
        if d:
            break
    return np.array(rews), out


@pytest.mark.parametrize("seed", [0, 17, 123])
def test_same_seed_reproduces_the_episode(cfg, seed):
    r1, o1 = _rollout(cfg, seed)
    r2, o2 = _rollout(cfg, seed)
    assert np.array_equal(r1, r2), "same seed produced different rewards"
    assert len(o1) == len(o2)
    for k, (a, b) in enumerate(zip(o1, o2)):
        assert np.array_equal(a, b), "observation %d differed under one seed" % k


def test_different_seeds_produce_different_episodes(cfg):
    r1, _ = _rollout(cfg, 0)
    r2, _ = _rollout(cfg, 1)
    same_length = (r1.shape == r2.shape)
    assert not (same_length and np.array_equal(r1, r2)), (
        "two different seeds produced an identical episode: the environment "
        "is ignoring its seed, and every 'over N seeds' number would be one "
        "episode repeated N times")


def test_actions_change_the_trajectory(cfg):
    """A residual with alpha=1 must actually move the arm differently.

    Guards the opposite failure from R2: if the action were dropped on the
    floor, every test above would still pass and the policy would be
    decorative.
    """
    rng = np.random.RandomState(2)
    acts = [rng.uniform(-1, 1, 5) for _ in range(40)]
    r_zero, _ = _rollout(cfg, 9, actions=[np.zeros(5)] * 40)
    r_act, _ = _rollout(cfg, 9, actions=acts)
    assert not (r_zero.shape == r_act.shape and np.array_equal(r_zero, r_act)), (
        "a full-scale random residual changed nothing")


def test_observation_is_finite_everywhere(cfg):
    """No NaN and no inf reaches the network, over a long random rollout.

    A single NaN in an observation propagates through the actor and comes out
    as a NaN action, which the projection would clip to... a NaN. This is the
    test that keeps `cond = inf` at a singular posture, or a zero-radius blob,
    from ending up in a joint command.
    """
    rng = np.random.RandomState(4)
    for seed in (0, 3, 8):
        env = AnalyticServoEnv(cfg, seed=seed)
        obs = env.reset()
        assert np.all(np.isfinite(obs)), "reset observation not finite"
        for k in range(200):
            obs, r, d, _i = env.step(rng.uniform(-1, 1, 5), alpha=1.0)
            assert np.all(np.isfinite(obs)), (
                "observation %d not finite: %r" % (k, obs))
            assert np.isfinite(r), "reward %d not finite" % k
            if d:
                obs = env.reset()


def test_vector_env_matches_single_env(cfg):
    """VectorAnalyticEnv[i] must be AnalyticServoEnv(seed + i), exactly."""
    venv = VectorAnalyticEnv(cfg, n_envs=3, seed=100)
    single = [AnalyticServoEnv(cfg, seed=100 + i) for i in range(3)]
    v_obs = venv.reset()
    s_obs = np.stack([e.reset() for e in single])
    assert np.array_equal(v_obs, s_obs)

    for _ in range(10):
        a = np.zeros((3, 5))
        v_obs, v_r, v_d, _vi = venv.step(a, alpha=0.0)
        rows = []
        for i, e in enumerate(single):
            o, r, d, _i = e.step(a[i], alpha=0.0)
            if d:
                o = e.reset()
            rows.append((o, r))
        assert np.allclose(v_r, [r for _o, r in rows])
        assert np.array_equal(v_obs, np.stack([o for o, _r in rows]))
