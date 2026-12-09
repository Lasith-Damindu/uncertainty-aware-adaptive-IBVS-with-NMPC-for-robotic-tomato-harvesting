"""Arm-body clearance on the approach (user decision 2026-10-28, item 5):
every moving collision body against the neighbouring fruit the detector
reported and the scene's trusses. plantfix pp_a4 pick 4: the WRIST broke a
neighbour's pedicel with no finger near it, which the finger load cells
cannot see."""
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from visual_servo_control import approach_clearance as AC


def pose(xyz=(0, 0, 0)):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def test_distance_to_each_primitive_is_exact_outside_and_negative_inside():
    P = np.array([[0.0, 0.0, 0.3], [0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    d = AC.dist_to_shape(P, pose(), np.full(3, 0.1), False, True)          # sphere r 0.1
    assert d == pytest.approx([0.2, -0.1, 0.1])
    d = AC.dist_to_shape(P, pose(), np.array([0.05, 0.05, 0.1]), True, False)  # cylinder
    assert d == pytest.approx([0.2, -0.05, 0.15])
    d = AC.dist_to_shape(np.array([[0.3, 0.4, 0.0]]), pose(), np.array([0.1, 0.1, 0.1]),
                         False, False)                                       # box corner
    assert d == pytest.approx([np.hypot(0.2, 0.3)])
    T = pose((1.0, 0.0, 0.0))                                                # moved
    assert AC.dist_to_shape(np.array([[1.0, 0.0, 0.3]]), T, np.full(3, 0.1), False, True) \
        == pytest.approx([0.2])


def test_segment_spheres_never_cover_less_than_the_cylinder():
    seg = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0856, 0.00625]])    # a single_plant peduncle
    c, r, idx = AC.segment_spheres(seg)
    assert len(c) == int(np.ceil(0.0856 / 0.00625)) and set(idx) == {0}
    rng = np.random.default_rng(0)
    z, a = rng.uniform(0, 0.0856, 2000), rng.uniform(0, 2 * np.pi, 2000)
    surf = np.c_[0.00625 * np.cos(a), 0.00625 * np.sin(a), z]
    inside = np.min(np.linalg.norm(surf[:, None] - c[None], axis=2) - r[None], axis=1)
    assert np.all(inside <= 1e-12)


def test_fruit_map_merges_repeat_detections_and_leaves_out_the_target():
    m = AC.FruitMap(0.03)
    m.add([0.30, -0.13, 0.17], 0.025)          # the target
    m.add([0.25, -0.11, 0.13], 0.024)          # a neighbour 6.8 cm away (pp_a4 fruit_05)
    m.add([0.251, -0.112, 0.131], 0.025)       # the neighbour again, 2 mm off
    m.add([np.nan, 0, 0], 0.02)                # no depth
    m.add([0.4, 0, 0], 0.0)                    # no size
    assert len(m.xyz) == 2 and m.r[1] == 0.025 and m.xyz[1][0] == pytest.approx(0.251)
    c, r = m.neighbours([0.30, -0.13, 0.17], 0.03)
    assert len(c) == 1 and c[0][0] == pytest.approx(0.251)


class Guard:
    """One sphere body ('wrist') at q[:3], one body fixed to base_link."""
    shapes = [("wrist", pose(), np.full(3, 0.01), False, True),
              ("bucket", pose(), np.full(3, 0.5), False, True)]
    groups = {"wrist": "wrist", "bucket": "base_link"}

    def transforms(self, q):
        return {"wrist": pose(q[:3]), "bucket": pose()}


def test_body_clearance_is_the_nearest_moving_body_and_ignores_fixed_ones():
    c = np.array([[0.05, 0.0, 0.0], [0.0, 0.2, 0.0]])
    hit = AC.body_clearance(Guard(), np.zeros(5), c, np.array([0.02, 0.02]), ["a", "b"])
    assert hit == (pytest.approx(0.02), "wrist", "a")    # the bucket (inside) is not counted
    assert AC.body_clearance(Guard(), np.zeros(5), np.zeros((0, 3)), np.zeros(0), []) is None


def test_single_plant_trusses_are_its_eight_peduncles():
    share = os.path.join(os.path.dirname(__file__), "..", "..", "..", "sim", "ua_ibvs_sim")
    sdf = os.path.join(share, "models", "single_plant", "model.sdf")
    seg, names = AC.truss_cylinders(sdf, r"_t\d+_ped_collision")
    assert len(seg) == 8 and all("_ped_collision" in n for n in names)
    assert sorted(n.split("__")[-1][:7] for n in names) == ["p00_t0%d" % i for i in range(8)]
    assert np.all(seg[:, 6] > 0) and np.all(np.linalg.norm(seg[:, 3:6] - seg[:, :3], axis=1) > 0)
    # the sequencer's default adds the rachis that carries the fruit, which
    # this plant draws but does not collide with (p00_tNN_rNN_visual)
    seg, names = AC.truss_cylinders(sdf, r"_t\d+_(ped_collision|r\d+_visual)")
    assert len(seg) == 8 + 16 and sum("_visual" in n for n in names) == 16


# the sequencer's use of it
G = pytest.importorskip("visual_servo_control.grasp_sequencer_node")


@pytest.fixture(autouse=True)
def _rclpy_running(monkeypatch):
    monkeypatch.setattr(G.rclpy, "ok", lambda: True)


def seq(neighbours, locked=None):
    s = object.__new__(G.Sequencer)
    s.approach_body_clearance = True
    s.approach_clearance_margin_m = 0.005
    s.view_reacquire_gate_m = 0.03
    s.q = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    s._planner = NS(guard=Guard())
    s._truss = (np.zeros((0, 3)), np.zeros(0), [])
    s._fruit_map = AC.FruitMap(0.03)
    s._target_live_xyz = None
    s._get_detection_attr = lambda d, k, default=None: d.get(k, default)
    s.ap = NS(locked=locked)
    s._observe_frame(NS(targets={i: {"detection": dict(
        table_frame_valid=True, table_x_m=x[0], table_y_m=x[1], table_z_m=x[2],
        long_axis_m=0.048)} for i, x in neighbours.items()}))
    s.get_logger = lambda: NS(info=print, warn=print, error=print)
    return s


TARGET = np.array([0.30, 0.0, 0.0])


def test_a_neighbour_inside_the_margin_stops_the_leg_and_says_what_and_how_close():
    s = seq({5: [0.0, 0.037, 0.0]})               # surface 0.037 - 0.024 - 0.010 = 3 mm
    why = s._clearance_check(TARGET)
    assert why and why.startswith("wrist 0.0030 m from fruit at") and "< approach_clearance_margin_m 0.005" in why
    s = seq({5: [0.0, 0.040, 0.0]})               # 6 mm: clear
    assert s._clearance_check(TARGET) is None
    s = seq({5: [0.0, 0.037, 0.0]})
    s.approach_body_clearance = False          # the flag restores the old legs
    assert s._clearance_check(TARGET) is None


def test_the_target_itself_never_counts_by_its_scan_point_or_its_live_track():
    assert seq({5: [0.0, 0.0, 0.0]})._clearance_check(np.zeros(3)) is None   # within the gate
    s = seq({9: [0.0, 0.037, 0.0]}, locked=9)    # the locked track, wherever it is now
    assert s._clearance_check(TARGET) is None and s._target_live_xyz is not None


def test_a_view_move_whose_path_passes_a_neighbour_is_refused_before_it_moves():
    s = seq({5: [0.0, 0.037, 0.0]})
    s.q = np.array([0.0, 0.2, 0.0, 0.0, 0.0])
    traj = [np.array([0.0, 0.2 - k * 0.02, 0.0, 0.0]) for k in range(11)]
    # the wrist (r 10 mm) at y = 0.2 - 0.02 k; the fruit (r 24 mm) at y 0.037:
    # clearance |y - 0.037| - 0.034 first falls under 5 mm at k = 7 (y 0.06)
    why = s._clearance_path(traj, TARGET)
    assert why and why.startswith("point 7 of 11: wrist -0.0110 m")
