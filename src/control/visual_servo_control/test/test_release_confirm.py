"""D-110: after opening at the drop, wait until the wrist load cell shows the
fruit gone (PP20 it9: 5/5 mod9 scored-outside fruit were still in the opened
jaw 1.25-3.18 s after release)."""
import collections
from types import SimpleNamespace as NS

import pytest

from visual_servo_control import grasp_sequencer_node as G
from visual_servo_core import cultivar

W = cultivar.fruit_mass_kg() * 9.81
GRIPPER = 3.0   # N, the empty jaw's own load at the wrist


@pytest.fixture(autouse=True)
def _rclpy_running(monkeypatch):
    monkeypatch.setattr(G.rclpy, "ok", lambda: True)


class _Log(object):
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(("info", m))

    def warn(self, m):
        self.lines.append(("warn", m))


def _seq(t_gone, cap=4.0, baseline=True):
    """Wrist reads gripper + fruit until sim t_gone, then the gripper alone."""
    log = _Log()
    s = NS(t=0.0, place_release_confirm_max_s=cap, place_release_confirm_frac=0.25,
           place_release_confirm_window_s=0.3,
           _wrist_before=[(0.0, 0.0, GRIPPER)] * 10 if baseline else [],
           _wrist_samples=collections.deque(maxlen=4000))

    def hold(sec):
        steps = int(round(sec / 0.02))
        for _ in range(steps):
            s.t += 0.02
            fz = GRIPPER + (W if s.t < t_gone else 0.0)
            s._wrist_samples.append((s.t, (0.0, 0.0, fz)))
    hold(0.3)   # samples already in the window when the wait starts
    s.t0 = s.t
    s._now, s._hold_still, s.get_logger = (lambda: s.t), hold, (lambda: log)
    return s, log


def test_off_returns_at_once():
    s, log = _seq(t_gone=10.0, cap=0.0)
    G.Sequencer._confirm_release(s)
    assert s.t == s.t0 and not log.lines


def test_an_empty_jaw_is_confirmed_without_waiting_long():
    s, log = _seq(t_gone=0.0)
    G.Sequencer._confirm_release(s)
    assert s.t - s.t0 < 0.06
    assert log.lines[-1][0] == "info" and "release confirmed (D-110)" in log.lines[-1][1]


def test_waits_until_the_fruit_leaves_the_jaw():
    s, log = _seq(t_gone=2.0)
    G.Sequencer._confirm_release(s)
    # gone at 2.0 s; the median of a 0.3 s window flips half a window later
    assert 2.0 <= s.t <= 2.0 + 0.3 + 0.06
    assert "release confirmed" in log.lines[-1][1] and "N <" in log.lines[-1][1]


def test_the_cap_proceeds_and_says_so_with_the_measured_load():
    s, log = _seq(t_gone=100.0, cap=1.0)
    G.Sequencer._confirm_release(s)
    assert abs((s.t - s.t0) - 1.0) < 0.06
    kind, msg = log.lines[-1]
    assert kind == "warn" and "NOT confirmed" in msg and "+%.3f N" % W in msg


def test_no_baseline_waits_to_the_cap():
    s, log = _seq(t_gone=0.0, cap=0.5, baseline=False)
    G.Sequencer._confirm_release(s)
    assert log.lines[-1][0] == "warn" and "none" in log.lines[-1][1]
