"""R6 -- the live-transition .npz says what it contains, and does not lie.

`residual_policy_node.write_transitions` is the only bridge between a live
Gazebo episode and a replay buffer. It runs once, at shutdown, on a machine
where the run that produced the data has already cost twenty minutes of wall
clock -- so a mistake in it is not noticed until the data is needed and is
never cheap to re-collect. This file is the check that does not need the
simulator.

IT COVERS THE WRITER, NOT THE CAPTURE PATH. Whether the node fills `_tr` with
the right observations is a property of the live run; that is exercised by
running the node against the sim with `log_transitions:=true`.

The method is called UNBOUND against a stand-in `self`, so no rclpy context,
no /clock and no simulator are required.
"""

import os
import types

import numpy as np
import pytest

from ua_ibvs_rl import features


@pytest.fixture()
def writer():
    """The unbound method, or a skip if rclpy is not on the path.

    residual_policy_node imports rclpy at module scope, which is present under
    a sourced install and absent under a bare `pytest` from a checkout. A skip
    there is honest; a stub for rclpy would be testing the stub.
    """
    pytest.importorskip("rclpy",
                        reason="residual_policy_node imports rclpy at module "
                               "scope; source install/setup.bash to run this")
    from ua_ibvs_rl.residual_policy_node import ResidualPolicyNode
    return ResidualPolicyNode.write_transitions


class _Log:
    def __init__(self):
        self.info_lines, self.warn_lines = [], []

    def info(self, m):
        self.info_lines.append(m)

    def warn(self, m):
        self.warn_lines.append(m)


def _fake(out, n=7, log=None):
    """A node stand-in holding `n` transitions, one of them unscored."""
    rng = np.random.default_rng(0)
    log = log or _Log()
    rew = [float(i) for i in range(n)]
    rew[2] = float("nan")                 # a step the reward could not score
    return types.SimpleNamespace(
        _log_tr=True, _tr_written=False,
        _tr=dict(obs=list(rng.normal(size=(n, features.observation_dim()))),
                 act=list(rng.normal(size=(n, 6))),
                 rew=rew,
                 next_obs=list(rng.normal(
                     size=(n, features.observation_dim()))),
                 done=[0.0] * (n - 1) + [1.0]),
        config_sha="deadbeef", git_sha="cafe1234", alpha=0.5,
        get_parameter=lambda _n: types.SimpleNamespace(value=str(out)),
        get_logger=lambda: log)


def _only_npz(d):
    f = [x for x in os.listdir(d) if x.endswith(".npz")]
    assert len(f) == 1, f
    return np.load(os.path.join(d, f[0]), allow_pickle=False)


def test_shapes_and_dtypes(tmp_path, writer):
    n, dim = 7, features.observation_dim()
    writer(_fake(tmp_path, n))
    z = _only_npz(tmp_path)
    assert z["obs"].shape == (n, dim)
    assert z["next_obs"].shape == (n, dim)
    assert z["act"].shape == (n, 6)
    assert z["rew"].shape == (n,)
    assert z["done"].shape == (n,)
    # float32 is what the replay buffer stores; float64 doubles a buffer that
    # already competes with the renderer for memory on this board.
    assert z["obs"].dtype == np.float32
    assert z["act"].dtype == np.float32


def test_an_unscored_reward_stays_nan(tmp_path, writer):
    """0.0 is a REAL reward on this scale. An unscored step is not 0.0."""
    writer(_fake(tmp_path))
    z = _only_npz(tmp_path)
    assert np.isnan(z["rew"][2])
    assert not np.isnan(z["rew"][[0, 1, 3, 4, 5, 6]]).any()


def test_exactly_one_terminal(tmp_path, writer):
    writer(_fake(tmp_path))
    z = _only_npz(tmp_path)
    assert int(z["done"].sum()) == 1
    assert z["done"][-1] == 1.0


def test_provenance_travels_with_the_data(tmp_path, writer):
    """A buffer whose layout or config differs from the trainer's is unusable,
    and the only way to find that out later is if the file says so."""
    writer(_fake(tmp_path))
    z = _only_npz(tmp_path)
    assert int(z["obs_dim"]) == features.observation_dim()
    assert len(z["layout"]) == len(features.LAYOUT)
    assert list(z["layout"]) == [n for n, _d, _c in features.LAYOUT]
    assert str(z["config_sha"]) == "deadbeef"
    assert str(z["git_sha"]) == "cafe1234"
    assert float(z["alpha"]) == pytest.approx(0.5)


def test_second_call_is_a_no_op(tmp_path, writer):
    """It is reachable twice -- once explicitly before the node is destroyed
    and once from atexit -- and must not write the episode twice."""
    f = _fake(tmp_path)
    writer(f)
    writer(f)
    _only_npz(tmp_path)                   # asserts there is exactly one


def test_an_empty_episode_warns_and_writes_nothing(tmp_path, writer):
    log = _Log()
    empty = _fake(tmp_path, log=log)
    empty._tr = dict(obs=[], act=[], rew=[], next_obs=[], done=[])
    writer(empty)
    assert not [x for x in os.listdir(tmp_path) if x.endswith(".npz")]
    assert any("0 transitions" in m for m in log.warn_lines), log.warn_lines


def test_logging_off_writes_nothing(tmp_path, writer):
    f = _fake(tmp_path)
    f._log_tr = False
    writer(f)
    assert not [x for x in os.listdir(tmp_path) if x.endswith(".npz")]
