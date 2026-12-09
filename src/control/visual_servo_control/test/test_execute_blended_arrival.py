"""Joint-space legs check arrival (defect found in T3/S38_place_seed2: the
transit and the drop descent reported success with shoulder_y pinned at its
limit, and the fruit was released 0.22 m from the drop point)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from visual_servo_control import grasp_sequencer_node as G


@pytest.fixture(autouse=True)
def _rclpy_running(monkeypatch):
    monkeypatch.setattr(G.rclpy, "ok", lambda: True)


def _seq(stuck_joint=None):
    """A sequencer stand-in whose arm follows each setpoint except stuck_joint."""
    s = NS(q=np.zeros(5), transit_vmax=0.8, plan_rate_hz=20.0,
           transit_arrive_tol_rad=0.02, transit_settle_s=3.0, t=0.0)

    def send_q(qq):
        q = np.array(s.q, float)
        tgt = np.asarray(qq, float)[:4]
        for i in range(4):
            if i != stuck_joint:
                q[i] = tgt[i]
        s.q = q

    def tick(rate):
        s.t += 1.0 / rate
    s._send_q, s._record_executed, s._tick, s._now = send_q, lambda: None, tick, lambda: s.t
    return s


def _traj(goal, n=20):
    return [np.asarray(goal) * k / n for k in range(1, n + 1)]


def test_arrives():
    s = _seq()
    ok, why = G.Sequencer._execute_blended(s, _traj([0.3, -0.2, 0.4, 0.1]))
    assert ok, why


def test_a_pinned_joint_fails_the_leg_and_says_which():
    s = _seq(stuck_joint=2)
    ok, why = G.Sequencer._execute_blended(s, _traj([0.3, -0.2, 0.4, 0.1]))
    assert not ok
    assert "shoulder_y" in why and "0.400 rad off" in why
    assert s.t >= 3.0                                   # it waited the settle time


def test_hold_at_end_commands_the_measured_pose_last():
    """D-91: the velocity controller keeps its last command, so the last thing
    a leg sends must be 'stay where you are', arrived or not."""
    for stuck in (None, 2):
        s = _seq(stuck_joint=stuck)
        sent = []
        inner = s._send_q
        s._send_q = lambda qq: (sent.append(np.asarray(qq, float)[:4].copy()), inner(qq))[1]
        s.transit_hold_at_end = True
        G.Sequencer._execute_blended(s, _traj([0.3, -0.2, 0.4, 0.1]))
        assert np.allclose(sent[-1], np.asarray(s.q, float)[:4])
    # off (the default): the last command is the trajectory's goal, as before
    s = _seq(stuck_joint=2)
    sent = []
    inner = s._send_q
    s._send_q = lambda qq: (sent.append(np.asarray(qq, float)[:4].copy()), inner(qq))[1]
    G.Sequencer._execute_blended(s, _traj([0.3, -0.2, 0.4, 0.1]))
    assert np.allclose(sent[-1], [0.3, -0.2, 0.4, 0.1])
