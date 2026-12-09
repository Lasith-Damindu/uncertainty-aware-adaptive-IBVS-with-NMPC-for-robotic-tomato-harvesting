"""Seeded disturbances for the greenhouse pick-and-place: the pure parts (T4.2).

No ROS. harvest_disturbances.py applies these to Gazebo. One RNG stream per
disturbance, all from the episode seed, so the schedule a seed produces does not
depend on which other streams are enabled.
"""
import math

import numpy as np

#: per-stream offsets added to the episode seed (any fixed distinct values)
STREAM = {"wind": 1, "occlusion": 2, "illumination": 3}


def rng(seed, stream):
    return np.random.default_rng(int(seed) * 1000 + STREAM[stream])


def poisson_schedule(r, rate_per_min, duration_range, horizon_s, extra=None):
    """[(t_start, duration, extra_draw)] for a Poisson process over horizon_s.

    extra: (lo, hi) for one more uniform draw per event (e.g. a light scale),
    taken in the same order as the event so the schedule is reproducible."""
    out = []
    if rate_per_min <= 0:
        return out
    t, lam = 0.0, rate_per_min / 60.0
    while True:
        t += r.exponential(1.0 / lam)
        if t >= horizon_s:
            return out
        dur = float(r.uniform(*duration_range))
        x = float(r.uniform(*extra)) if extra is not None else None
        out.append((float(t), dur, x))


class OUAirSpeed:
    """Horizontal air speed, one Ornstein-Uhlenbeck process per axis:
    dv = -(v/tau) dt + sigma sqrt(2/tau) dW (stationary SD sigma)."""

    def __init__(self, r, sigma, tau):
        self.r, self.sigma, self.tau = r, float(sigma), float(tau)
        self.v = np.zeros(2)

    def step(self, dt):
        dW = self.r.normal(0.0, math.sqrt(dt), 2)
        self.v += -self.v / self.tau * dt + self.sigma * math.sqrt(2.0 / self.tau) * dW
        return self.v.copy()


def drag_force(v_air, radius_m, cd, rho):
    """Quadratic drag on a sphere of radius_m: 0.5 rho Cd (pi R^2) |v| v, N."""
    v = np.asarray(v_air, float)
    return 0.5 * rho * cd * math.pi * radius_m ** 2 * float(np.linalg.norm(v)) * v


def occluder_pose(cam_xyz, fruit_xyz, fraction):
    """(xyz, yaw): fraction of the way from the fruit toward the camera, the
    leaf's normal (its x axis) turned toward the camera in the horizontal plane."""
    cam, fruit = np.asarray(cam_xyz, float), np.asarray(fruit_xyz, float)
    p = fruit + fraction * (cam - fruit)
    d = cam - fruit
    return p, float(math.atan2(d[1], d[0]))


def nearest_to_axis(cam_xyz, axis, fruit_xyz, max_range_m):
    """Name of the fruit in front of the camera nearest its optical axis, or None."""
    cam, a = np.asarray(cam_xyz, float), np.asarray(axis, float) / np.linalg.norm(axis)
    best = None
    for name, p in fruit_xyz.items():
        d = np.asarray(p, float) - cam
        z = float(d @ a)
        if z <= 0.0 or np.linalg.norm(d) > max_range_m:
            continue
        off = float(np.linalg.norm(d - z * a))
        if best is None or off < best[1]:
            best = (name, off)
    return None if best is None else best[0]


def leaf_sdf(name, w, h):
    """A static, visual-only leaf (no collision: it occludes, it does not push)."""
    return ('<?xml version="1.0"?><sdf version="1.9"><model name="%s"><static>true</static>'
            '<link name="leaf"><visual name="v"><geometry><box><size>0.002 %.4f %.4f</size>'
            '</box></geometry><material><ambient>0.10 0.35 0.08 1</ambient>'
            '<diffuse>0.15 0.45 0.10 1</diffuse></material></visual></link></model></sdf>'
            % (name, w, h))
