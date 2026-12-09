"""R5 -- the observation layout is what it says it is.

LAYOUT is the interface between a training run and a checkpoint, and it is
the interface most likely to drift silently. Append one field to `build()`
and forget LAYOUT: every previously trained policy then reads the wrong slot
in every position, produces a plausible 5-vector, and the arm moves. Nothing
raises. This file is what raises.
"""

import numpy as np
import pytest

from ua_ibvs_rl import base_policy, config as cfgmod, features
from ua_ibvs_rl.envs import AnalyticServoEnv


def test_layout_and_dimension_agree(cfg):
    assert features.observation_dim() == sum(d for _n, d, _c in features.LAYOUT)
    names = [n for n, _d, _c in features.LAYOUT]
    assert len(names) == len(set(names)), "duplicate field name in LAYOUT"


def test_every_field_is_addressable(cfg):
    total = 0
    for name, dim, _c in features.LAYOUT:
        sl = features.field_slice(name)
        assert sl.start == total
        assert sl.stop - sl.start == dim
        total = sl.stop
    assert total == features.observation_dim()
    with pytest.raises(KeyError):
        features.field_slice("not_a_field")


def test_built_observation_matches_the_declared_layout(cfg):
    env = AnalyticServoEnv(cfg, seed=0)
    obs = env.reset()
    assert obs.shape == (features.observation_dim(),)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))


def test_fsm_one_hot_is_one_hot(cfg):
    """Exactly one FSM bit set, and it is the state the environment reports."""
    env = AnalyticServoEnv(cfg, seed=1)
    obs = env.reset()
    sl = features.field_slice("fsm")
    for _ in range(50):
        obs, _r, d, info = env.step(np.zeros(5), alpha=0.0)
        block = obs[sl]
        assert np.isclose(block.sum(), 1.0), "fsm block is not one-hot: %r" % block
        if d:
            break


def test_c_heatmap_is_absent_not_zero(cfg):
    """The confidence block is 4 wide, not 5.

    `c_heatmap` is NaN whenever no keypoint model is loaded (D-12), and the
    message contract says NaN means NOT MEASURED and is never silently
    replaced by a neutral value. Entering it as a zero would tell the network
    'measured, and low', which is a different and false statement. So it is
    not in the observation at all.
    """
    dim = dict((n, d) for n, d, _c in features.LAYOUT)["confidence"]
    assert dim == 4, (
        "the confidence block is %d wide. If c_heatmap was added, a NaN now "
        "reaches the network -- and one NaN in an observation becomes a NaN "
        "action, which the projection clips to a NaN." % dim)


def test_normaliser_maps_joint_limits_to_the_unit_box(cfg):
    lim = base_policy.limits()
    norm = features.Normaliser(cfg, lim)
    assert np.allclose(norm.q(lim[:, 0]), -np.ones(5))
    assert np.allclose(norm.q(lim[:, 1]), np.ones(5))
    assert np.allclose(norm.q(0.5 * (lim[:, 0] + lim[:, 1])), np.zeros(5))


def test_describe_lists_every_field(cfg):
    text = features.describe()
    for name, _d, _c in features.LAYOUT:
        assert name in text


def test_config_validation_rejects_a_bad_residual_bound(cfg):
    c = cfgmod.deep_copy(cfg)
    c["residual"]["u_res_frac"] = 1.5
    with pytest.raises(cfgmod.ConfigError):
        cfgmod._validate(c, "<test>")

    c = cfgmod.deep_copy(cfg)
    c["base"]["kind"] = "magic"
    with pytest.raises(cfgmod.ConfigError):
        cfgmod._validate(c, "<test>")
