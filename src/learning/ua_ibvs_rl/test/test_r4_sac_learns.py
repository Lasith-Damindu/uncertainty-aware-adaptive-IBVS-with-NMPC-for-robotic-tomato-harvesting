"""R4 -- SAC learns. On a toy problem with a known answer, not on the rig.

WHY A TOY. A test that trains on the servo environment would take minutes,
would be flaky (SAC on a hard task does not converge every seed), and when it
failed would not say WHERE. The optimiser and the task are separate concerns:
this file asserts the optimiser is correct, and `eval_residual.py` measures
whether it helps on the task.

The toy is a contextual bandit with a closed-form optimum: reward
-||a - f(o)||^2 for a fixed random linear f. A correct SAC drives the
deterministic action to f(o); a SAC with a sign error in the log-probability
correction, a target that bootstraps through the actor, or a temperature that
runs away does not. Every one of those is a bug this file has to catch,
because none of them raises.
"""

import numpy as np
import pytest

torch = pytest.importorskip(
    "torch", reason="torch is required for the learner; the environment, the "
                    "safety projection and the base controller are all "
                    "testable without it, and those tests do not skip")

from ua_ibvs_rl import config as cfgmod, policy_io, replay, sac  # noqa: E402


OBS_DIM = 6
ACT_DIM = 5


def _target(W, obs):
    return np.tanh(obs @ W)


def _small_cfg(cfg):
    c = cfgmod.deep_copy(cfg)
    c["sac"]["hidden"] = [64, 64]
    c["sac"]["batch_size"] = 128
    c["sac"]["lr_actor"] = 1.0e-3
    c["sac"]["lr_critic"] = 1.0e-3
    c["sac"]["lr_alpha"] = 1.0e-3
    return c


def test_sac_solves_a_contextual_bandit(cfg):
    rng = np.random.RandomState(0)
    W = rng.uniform(-1.0, 1.0, size=(OBS_DIM, ACT_DIM))

    c = _small_cfg(cfg)
    agent = sac.SAC(OBS_DIM, ACT_DIM, c, seed=0)
    buf = replay.ReplayBuffer(20000, OBS_DIM, ACT_DIM, seed=0)

    def fill(n, policy=None):
        for _ in range(n):
            o = rng.uniform(-1.0, 1.0, OBS_DIM).astype(np.float32)
            a = (rng.uniform(-1.0, 1.0, ACT_DIM) if policy is None
                 else policy.act(o))
            r = -float(np.sum((a - _target(W, o)) ** 2))
            # Every transition is terminal: a one-step bandit has no
            # bootstrap. Marking them non-terminal would make the critic fit a
            # discounted sum of a value that does not exist.
            buf.add(o, a, r, o, True)

    fill(2000)
    for k in range(4000):
        agent.update(buf)
        if k % 500 == 0 and k:
            fill(200, agent)

    probe = rng.uniform(-1.0, 1.0, (400, OBS_DIM)).astype(np.float32)
    got = agent.act(probe, deterministic=True)
    want = _target(W, probe)
    mse = float(np.mean((got - want) ** 2))
    assert mse < 0.05, (
        "SAC did not solve a bandit with a closed-form optimum: MSE %.4f "
        ">= 0.05. The residual formulation is not what failed here -- the "
        "optimiser is." % mse)

    assert 1e-4 < float(agent.alpha) < 5.0, (
        "entropy temperature ran away to %.4g; the automatic adjustment is "
        "broken" % float(agent.alpha))


def test_deterministic_action_is_repeatable(cfg):
    agent = sac.SAC(OBS_DIM, ACT_DIM, _small_cfg(cfg), seed=1)
    o = np.zeros(OBS_DIM, dtype=np.float32)
    a1 = agent.act(o, deterministic=True)
    a2 = agent.act(o, deterministic=True)
    assert np.array_equal(a1, a2), (
        "the deterministic action changed between two calls on the same "
        "observation; two identical frames would command two different "
        "things on the arm")
    assert np.all(np.abs(a1) <= 1.0)


def test_stochastic_action_is_not_repeatable(cfg):
    agent = sac.SAC(OBS_DIM, ACT_DIM, _small_cfg(cfg), seed=1)
    o = np.zeros(OBS_DIM, dtype=np.float32)
    draws = np.stack([agent.act(o, deterministic=False) for _ in range(8)])
    assert np.std(draws) > 1e-6, "the stochastic policy is not exploring"


def test_checkpoint_roundtrip_and_layout_guard(cfg, tmp_path):
    from ua_ibvs_rl import features

    small = _small_cfg(cfg)
    agent = sac.SAC(features.observation_dim(), ACT_DIM, small, seed=2)
    path = str(tmp_path / "ckpt.pt")
    # Save the config the agent was actually BUILT from. A checkpoint whose
    # stored config disagrees with its own weights is the bug this whole
    # module exists to prevent, so the test must not create one by accident.
    policy_io.save(path, agent, small, "deadbeef", "abc1234", 123)

    payload = policy_io.load(path)
    assert payload["config_sha256"] == "deadbeef"
    assert payload["git_sha"] == "abc1234"
    assert payload["base_kind"] == small["base"]["kind"]

    restored = policy_io.build_agent(payload, small)
    probe = np.random.RandomState(0).uniform(
        -1, 1, (16, features.observation_dim())).astype(np.float32)
    assert np.allclose(agent.act(probe, deterministic=True),
                       restored.act(probe, deterministic=True), atol=1e-6)

    # A checkpoint from a different observation layout must be REFUSED, not
    # loaded into a network that will read confidence where it expects depth.
    bad = policy_io.load(path)
    bad["obs_layout"] = [["e_hat", 3], ["something_else", 41]]
    torch.save(bad, path)
    with pytest.raises(policy_io.CheckpointError):
        policy_io.load(path)


def test_torchscript_export_matches_the_eager_actor(cfg, tmp_path):
    from ua_ibvs_rl import features
    agent = sac.SAC(features.observation_dim(), ACT_DIM, _small_cfg(cfg), seed=3)
    path, err = policy_io.export_torchscript(agent, str(tmp_path / "p.ts"))
    assert err < 1e-5
    m = torch.jit.load(path)
    probe = torch.randn(4, features.observation_dim())
    with torch.no_grad():
        ref, _ = agent.actor(probe, deterministic=True, with_logprob=False)
    assert torch.allclose(m(probe), ref, atol=1e-5)
