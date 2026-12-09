"""Every command path is held to the joint-rate cap (readiness T2.1).

Replays a STALLED search sweep through the real code -- _search_sweep_step ->
_move_jaw_to -> _send_q -> CommandPublisher -- against an arm that never moves.
That is the report's E0 situation ("the search sweep then stalled 0.044 m from
its target while commanding up to 3.46 rad/s"): the leg integrates its
reference, CommandPublisher sends (reference - measured)/dt, and with the arm
stuck that grows without bound.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from visual_servo_control import command_out
from visual_servo_control import grasp_sequencer_node as G


@pytest.fixture(autouse=True)
def _rclpy_running(monkeypatch):
    monkeypatch.setattr(G.rclpy, "ok", lambda: True)


class FakeNode:
    def __init__(self, clamp):
        # the joint-limit margin has its own tests (test_joint_limit_margin.py);
        # these start from q = 0, which is base_y's upper limit
        self.sent, self.params = [], {"joint_rate_clamp": clamp, "joint_limit_margin_rad": 0.0}
        self.warnings = []

    def create_publisher(self, _type, _topic, _depth):
        return NS(publish=lambda m: self.sent.append(np.array(m.data)))

    def has_parameter(self, n):
        return n in self.params

    def declare_parameter(self, n, v):
        self.params.setdefault(n, v)

    def get_parameter(self, n):
        return NS(value=self.params[n])

    def get_logger(self):
        return NS(warn=lambda m, **k: self.warnings.append(m), info=lambda *a, **k: None,
                  error=lambda *a, **k: None)


def stalled_sequencer(clamp):
    node = FakeNode(clamp)
    s = object.__new__(G.Sequencer)
    s.t = 0.0
    s._now = lambda: s.t
    s._tick = lambda hz: setattr(s, "t", s.t + 1.0 / hz)
    s._sleep = lambda dt: setattr(s, "t", s.t + dt)
    s._hold_still = lambda dur: setattr(s, "t", s.t + dur)
    s.get_logger = node.get_logger
    s.rate_hz = 20.0
    s.q = np.array([0.0, -2.0995, 2.7322, 1.3708, 0.0])    # home; NEVER changes: stalled
    s.joint_names = ["base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot"]
    s.gripper_len = G.K.GRIPPER_LEN_DEFAULT
    s.advance_speed = 0.04
    s.move_timeout_s = 30.0
    s.arrive_settle_s, s.arrive_tol_m = 1.5, 0.002
    s.correct_timeout_s, s.correct_gain = 8.0, 1.0
    s.correct_progress_m, s.correct_stall_s = 0.001, 2.0
    s._record_executed = lambda: None
    s._contact_load = lambda: 0.0
    s._contact_abort = lambda: None
    s._guard_trip = None
    s._slow_prev = None
    s.search_step_deg = 15.0
    s._search_sweep_direction = 1
    s._search_sweep_count = 0
    s.max_search_sweeps = 12
    s._publish_search_sweep = lambda: None
    s.cmd = command_out.CommandPublisher(node, "/arm_cmd/sequencer", command_out.VELOCITY)
    return s, node


def test_unclamped_stalled_sweep_exceeds_the_cap():
    """The replay reproduces the defect: without the cap, commands blow past it."""
    s, node = stalled_sequencer(clamp=False)
    s._search_sweep_step()
    peak = max(np.max(np.abs(v)) for v in node.sent)
    assert peak > 0.8, peak


def test_stalled_sweep_stays_within_the_cap():
    s, node = stalled_sequencer(clamp=True)
    s._search_sweep_step()
    caps = command_out.rate_caps(5)
    assert node.sent
    for v in node.sent:
        assert np.all(np.abs(v) <= caps + 1e-12), (v, caps)
    assert any("joint-rate clamp" in w for w in node.warnings)


def test_caps_are_the_servo_cap_never_above_the_urdf():
    caps = command_out.rate_caps(5)
    from visual_servo_core import urdf_limits, vs_common as V
    lim = urdf_limits.joint_limits()
    for c, j in zip(caps, V.JOINT_ORDER):
        assert c <= lim[j]["velocity"] and c == pytest.approx(min(0.8, lim[j]["velocity"]))


def test_clamp_keeps_the_direction():
    node = FakeNode(True)
    cp = command_out.CommandPublisher(node, "/x", command_out.VELOCITY)
    q = np.zeros(5)
    cp.publish(q, q + np.array([0.3, -0.15, 0.0, 0.06, 0.0]), 0.1)   # 3, -1.5, 0, 0.6 rad/s
    v = node.sent[-1]
    assert np.max(np.abs(v)) == pytest.approx(0.8)
    assert np.allclose(v / np.linalg.norm(v), np.array([3, -1.5, 0, 0.6, 0]) / np.linalg.norm([3, -1.5, 0, 0.6, 0]))


def test_under_the_cap_nothing_changes():
    node = FakeNode(True)
    cp = command_out.CommandPublisher(node, "/x", command_out.VELOCITY)
    cp.publish(np.zeros(5), np.full(5, 0.01), 0.05)                 # 0.2 rad/s
    assert np.allclose(node.sent[-1], 0.2)
