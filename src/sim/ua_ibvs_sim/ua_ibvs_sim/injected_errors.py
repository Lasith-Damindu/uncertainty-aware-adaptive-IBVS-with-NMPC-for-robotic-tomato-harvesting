"""Injected errors, the pure parts (readiness T4.3).

No ROS. image_delay_relay.py and actuator_lag.py apply these. Every draw comes
from the episode seed; a decision about a FRAME is keyed by its acquisition
stamp, so the colour and depth images of one frame get the same delay and are
dropped together (the detector pairs them by stamp).
"""
import hashlib
import math

import numpy as np

STREAM = {"hand_eye": 11, "image": 12, "actuator": 13}


def rng(seed, stream):
    return np.random.default_rng(int(seed) * 1000 + STREAM[stream])


def hand_eye_error(seed, xyz_m, rpy_rad):
    """(xyz string, rpy string) for the xacro args, uniform per axis in +-range."""
    r = rng(seed, "hand_eye")
    xyz = r.uniform(-xyz_m, xyz_m, 3)
    rpy = r.uniform(-rpy_rad, rpy_rad, 3)
    return " ".join("%.6f" % v for v in xyz), " ".join("%.6f" % v for v in rpy)


def _u01(seed, stamp_ns, salt):
    """A uniform draw that depends only on (seed, frame stamp, salt)."""
    h = hashlib.sha256(("%d|%d|%s" % (seed, stamp_ns, salt)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def frame_fate(seed, stamp_ns, lat_min, lat_max, drop_prob):
    """(dropped, delay_s) for the frame with this acquisition stamp."""
    if _u01(seed, stamp_ns, "drop") < drop_prob:
        return True, None
    return False, lat_min + (lat_max - lat_min) * _u01(seed, stamp_ns, "delay")


class InOrderQueue:
    """Deliver delayed messages without reordering: a message is due at
    max(arrival + delay, previous due time)."""

    def __init__(self):
        self.q = []
        self.last_due = -math.inf

    def push(self, now, delay, item):
        due = max(now + delay, self.last_due)
        self.last_due = due
        self.q.append((due, item))

    def pop_due(self, now):
        out = [it for due, it in self.q if due <= now]
        self.q = [(due, it) for due, it in self.q if due > now]
        return out


class Actuator:
    """Per-joint first-order lag and backlash on velocity commands.

    lag: v_out += (v_cmd - v_out) dt / tau. backlash: after the commanded
    direction reverses, the joint outputs zero until the command has asked for
    `backlash` rad of motion in the new direction (the gear crossing its play)."""

    def __init__(self, tau, backlash):
        self.tau = np.asarray(tau, float)
        self.b = np.asarray(backlash, float)
        n = len(self.tau)
        self.v = np.zeros(n)
        self.dir = np.zeros(n)
        self.taken = np.zeros(n)     # play taken up since the last reversal

    def step(self, v_cmd, dt):
        v_cmd = np.asarray(v_cmd, float)
        s = np.sign(v_cmd)
        rev = (s != 0) & (self.dir != 0) & (s != self.dir)
        self.taken[rev] = 0.0
        self.dir[s != 0] = s[s != 0]
        self.taken += np.abs(v_cmd) * dt
        through = np.where(self.taken >= self.b, v_cmd, 0.0)
        a = np.clip(dt / np.maximum(self.tau, 1e-9), 0.0, 1.0)
        self.v += (through - self.v) * a
        return self.v.copy()


def draw_actuator(seed, n, tau_range, backlash_range):
    r = rng(seed, "actuator")
    return r.uniform(*tau_range, n), r.uniform(*backlash_range, n)
