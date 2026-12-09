"""Seeded harvest-scene disturbances: the pure parts (readiness T4.2)."""
import math

import numpy as np
import pytest

from ua_ibvs_sim import harvest_disturbance_model as M


def test_same_seed_same_schedule_streams_independent():
    a = M.poisson_schedule(M.rng(7, "occlusion"), 3.0, (0.5, 2.0), 600.0)
    b = M.poisson_schedule(M.rng(7, "occlusion"), 3.0, (0.5, 2.0), 600.0)
    c = M.poisson_schedule(M.rng(8, "occlusion"), 3.0, (0.5, 2.0), 600.0)
    assert a == b and a != c
    # the light stream with the same seed is a different stream
    li = M.poisson_schedule(M.rng(7, "illumination"), 3.0, (0.5, 2.0), 600.0)
    assert li != a


def test_poisson_rate_and_durations():
    s = M.poisson_schedule(M.rng(1, "occlusion"), 3.0, (0.5, 2.0), 36000.0, extra=(0.3, 1.3))
    assert len(s) == pytest.approx(3.0 * 600, rel=0.06)        # 3 / min over 10 h
    assert all(0.5 <= d <= 2.0 and 0.3 <= x <= 1.3 for _, d, x in s)
    assert M.poisson_schedule(M.rng(1, "occlusion"), 0.0, (0.5, 2.0), 60.0) == []


def test_ou_air_speed_is_stationary_at_sigma():
    ou = M.OUAirSpeed(M.rng(3, "wind"), 0.5, 2.0)
    v = np.array([ou.step(0.1) for _ in range(200000)])
    assert np.std(v[20000:, 0]) == pytest.approx(0.5, rel=0.08)


def test_drag_on_a_tomato_is_tiny_at_greenhouse_air_speed():
    F = M.drag_force([0.5, 0.0], 0.02735, 0.47, 1.2)
    assert F[0] == pytest.approx(0.5 * 1.2 * 0.47 * math.pi * 0.02735 ** 2 * 0.25)
    assert F[0] < 3e-4                                          # ~2e-4 N


def test_occluder_sits_between_camera_and_fruit_facing_the_camera():
    xyz, yaw = M.occluder_pose([0.0, 0.0, 1.0], [0.3, 0.0, 1.0], 0.35)
    assert xyz.tolist() == pytest.approx([0.195, 0.0, 1.0])
    assert yaw == pytest.approx(math.pi)


def test_target_is_the_fruit_nearest_the_optical_axis_in_front():
    fruit = {"a": (0.3, 0.05, 1.0), "b": (0.3, 0.0, 1.01), "behind": (-0.3, 0.0, 1.0)}
    assert M.nearest_to_axis((0, 0, 1.0), (1, 0, 0), fruit, 0.6) == "b"
    assert M.nearest_to_axis((0, 0, 1.0), (-1, 0, 0), {"a": fruit["a"]}, 0.6) is None


def test_leaf_has_no_collision():
    assert "<collision" not in M.leaf_sdf("leaf", 0.08, 0.06)
