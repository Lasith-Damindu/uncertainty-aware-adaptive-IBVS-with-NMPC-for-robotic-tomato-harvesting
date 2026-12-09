"""No command carries a joint onto its URDF position limit (DART 6.12 loses a
velocity-commanded joint there: gz-sim #1684; MEASURED in T3/S38_place_seed2)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from visual_servo_control import command_out
from visual_servo_core import vs_common as V


class FakeNode:
    def __init__(self, margin=0.02):
        self.sent, self.params = [], {"joint_rate_clamp": True, "joint_limit_margin_rad": margin}

    def create_publisher(self, _type, _topic, _depth):
        return NS(publish=lambda m: self.sent.append(np.array(m.data)))

    def has_parameter(self, n):
        return n in self.params

    def declare_parameter(self, n, v):
        self.params.setdefault(n, v)

    def get_parameter(self, n):
        return NS(value=self.params[n])

    def get_logger(self):
        return NS(warn=lambda *a, **k: None)


HI = V.URDF_LIMITS[2, 1]          # shoulder_y upper, the S38 joint


def _q(shoulder):
    q = np.array([0.0, -1.5, 0.0, 0.5, 0.0])
    q[2] = shoulder
    return q


def test_a_step_toward_the_limit_stops_at_the_margin():
    node = FakeNode()
    cp = command_out.CommandPublisher(node, "/x", command_out.VELOCITY)
    q = _q(HI - 0.03)
    cp.publish(q, q + np.array([0, 0, 0.04, 0, 0]), 0.05)        # would end at HI + 0.01
    v = node.sent[-1]
    assert q[2] + v[2] * 0.05 == pytest.approx(HI - 0.02)
    assert cp.limit_stops == 1


def test_at_the_limit_moving_away_is_untouched():
    node = FakeNode()
    cp = command_out.CommandPublisher(node, "/x", command_out.VELOCITY)
    q = _q(HI)                                                  # where S38 got stuck
    cp.publish(q, q + np.array([0, 0, -0.04, 0, 0]), 0.05)      # -0.8 rad/s, away
    assert node.sent[-1][2] == pytest.approx(-0.8)
    assert cp.limit_stops == 0


def test_inside_the_margin_never_pushes_further_in():
    node = FakeNode()
    cp = command_out.CommandPublisher(node, "/x", command_out.VELOCITY)
    q = _q(HI - 0.005)
    cp.publish(q, q + np.array([0, 0, 0.01, 0, 0]), 0.05)
    assert node.sent[-1][2] == 0.0


def test_lower_limit_and_margin_zero_is_off():
    node = FakeNode()
    cp = command_out.CommandPublisher(node, "/x", command_out.VELOCITY)
    q = _q(1.0)
    q[1] = V.URDF_LIMITS[1, 0] + 0.01                           # base_y near -pi
    cp.publish(q, q + np.array([0, -0.04, 0, 0, 0]), 0.05)
    assert node.sent[-1][1] == 0.0
    off = FakeNode(margin=0.0)
    cp0 = command_out.CommandPublisher(off, "/x", command_out.VELOCITY)
    cp0.publish(q, q + np.array([0, -0.04, 0, 0, 0]), 0.05)
    assert off.sent[-1][1] == pytest.approx(-0.8)
