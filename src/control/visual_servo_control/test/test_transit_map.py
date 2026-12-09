"""D-84: the traversal map (transit_map.py) -- geometry helpers, the retiming,
Dijkstra against Bellman-Ford on the same graph, and obstacle avoidance."""
import numpy as np
import pytest

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import vs_common as V
from visual_servo_control import transit_map as TM

scipy = pytest.importorskip("scipy")
from scipy.sparse import csr_matrix                      # noqa: E402
from scipy.sparse.csgraph import bellman_ford, dijkstra  # noqa: E402

GL = K.GRIPPER_LEN_DEFAULT


def _T(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def _transforms(q):
    q = np.asarray(q, float)
    return {"base_link": np.eye(4), "upper": K.fkine_upto(q, 2), "fore": K.fkine_upto(q, 3),
            "tool": K.fkine(q), "wall": np.eye(4)}


def _body(extra_static=()):
    shapes = [("upper", _T([K.L1 / 2, 0, 0]), np.array([K.L1 / 2, 0.02, 0.02]), False, False),
              ("fore", _T([K.L2 / 2, 0, 0]), np.array([K.L2 / 2, 0.02, 0.02]), False, False),
              ("tool", _T([0, 0, GL / 2]), np.array([0.02, 0.03, GL / 2]), False, False)]
    groups = {"base_link": "base_link", "upper": "upper", "fore": "fore", "tool": "tool"}
    for name, T, ext in extra_static:
        shapes.append((name, T, np.asarray(ext, float), False, False))
        groups[name] = "base_link"
    return TM.Body(shapes, groups, set(), _transforms, list(V.JOINT_ORDER))


def _map(cloud=None, extra_static=(), steps=(9, 6, 7, 6), **kw):
    tm = TM.TransitMap(_body(extra_static), V.LIMITS, lambda q: K.jaw_position(q, GL),
                       cloud=cloud, steps=steps, **kw)
    tm.build()
    return tm


def test_box_cover_reaches_the_faces_and_is_not_fat():
    ext = np.array([0.03, 0.045, 0.0675])
    c, r = TM.cover_spheres(ext, False, False)
    s = ext[0]
    # the two large faces are covered between the outermost sphere centres
    pts = [np.array([sx * s, y, z]) for sx in (-1, 1)
           for y in np.linspace(-ext[1] + 0.75 * s, ext[1] - 0.75 * s, 9)
           for z in np.linspace(-ext[2] + 0.75 * s, ext[2] - 0.75 * s, 13)]
    for p in pts:
        assert np.min(np.linalg.norm(c - p, axis=1) - r) <= 1e-9
    # fatter than the faces by (fat - 1) * s, longer at the ends by (fat - pitch) * s
    out = np.max(np.abs(c) + r[:, None] - ext, axis=0)
    assert out[0] <= 0.15 * s + 1e-9
    assert np.all(out[1:] <= 0.40 * s + 1e-9)


def test_box_distance_is_signed():
    T = _T([1.0, 0.0, 0.0])
    d = TM.box_distance(np.array([[1.0, 0.0, 0.0], [1.3, 0.0, 0.0], [1.0, 0.25, 0.0]]),
                        T, np.array([0.1, 0.1, 0.1]))
    assert d[0] == pytest.approx(-0.1) and d[1] == pytest.approx(0.2) and d[2] == pytest.approx(0.15)


def test_retime_arrives_at_rest_inside_the_rate_cap_and_beats_stopping():
    w = [np.array([0.0, -2.0, 2.5, 1.2]), np.array([-0.4, -1.8, 2.3, 1.3]),
         np.array([-1.1, -1.5, 1.9, 1.5])]
    vmax, rate, blend = 0.8, 20.0, 0.4
    traj, T = TM.retime(w, vmax, rate, blend)
    assert np.allclose(traj[-1], w[-1], atol=1e-9)
    steps = np.abs(np.diff(np.vstack([w[0], traj]), axis=0))
    assert steps.max() * rate <= vmax + 1e-6
    # at rest at both ends: first and last steps are small against the cruise step
    assert steps[0].max() < 0.2 * vmax / rate and steps[-1].max() < 0.2 * vmax / rate
    assert T == pytest.approx(TM.path_time(w, vmax) + blend, abs=2.0 / rate)
    assert T < TM.quintic_time(w, vmax)
    # corner cut bounded by |dv| * blend / 8
    v1, v2 = (w[1] - w[0]) / (np.max(np.abs(w[1] - w[0])) / vmax), \
             (w[2] - w[1]) / (np.max(np.abs(w[2] - w[1])) / vmax)
    cut = np.min(np.max(np.abs(traj - w[1]), axis=1))
    assert cut <= np.max(np.abs(v2 - v1)) * blend / 8 + vmax / rate


def test_dijkstra_matches_bellman_ford_on_the_map_graph():
    tm = _map()
    g = csr_matrix((tm.data, tm.indices, tm.indptr), shape=(tm.n + 2, tm.n + 2))
    free = np.flatnonzero(tm.clear >= tm.hard_m)
    rng = np.random.default_rng(3)
    for src in rng.choice(free, 3, replace=False):
        d1 = dijkstra(g, directed=True, indices=int(src))
        d2 = bellman_ford(g, directed=True, indices=int(src))
        ok = np.isfinite(d1)
        assert np.array_equal(ok, np.isfinite(d2))
        assert np.allclose(d1[ok], d2[ok], rtol=1e-12, atol=1e-12)


def test_free_space_plan_is_the_direct_segment():
    tm = _map()
    a, b = np.array([0.0, -1.6, 1.6, 0.6]), np.array([-0.6, -1.2, 1.2, 0.9])
    path, info = tm.plan(a, b)
    assert path is not None and len(path) == 2 and info["via"] == "direct"
    assert info["cost"] == pytest.approx(
        (0.6 + tm.eps * np.abs(b - a).sum()) / tm.vmax, rel=1e-6)


def _wall_cloud(yaw, r0=0.12, r1=0.45, z0=-0.2, z1=0.6):
    """A vertical sheet of points in the half-plane at base yaw `yaw`."""
    rr, zz = np.meshgrid(np.arange(r0, r1, 0.006), np.arange(z0, z1, 0.006))
    return np.stack([rr.ravel() * np.cos(yaw), rr.ravel() * np.sin(yaw), zz.ravel()], axis=1)


def test_plan_goes_around_a_wall_the_direct_move_would_cross():
    # arm stretched forward and low, a sheet at yaw -0.4 between start (0.2)
    # and goal (-1.0) that ends at z = 0.6: over the top is the only way
    tm = _map(cloud=_wall_cloud(-0.4, z1=0.22), steps=(13, 7, 8, 7))
    a = np.array([0.2, -1.2, 1.4, 0.9])
    b = np.array([-1.0, -1.2, 1.4, 0.9])
    assert tm.clearance(a) > 0.0 and tm.clearance(b) > 0.0
    cost, dmin = tm.segment_cost(a, b)
    assert cost is None and dmin < 0.0                       # the straight sweep hits it
    path, info = tm.plan(a, b)
    assert path is not None, info
    assert info["via"] == "dijkstra" and len(path) >= 3
    assert info["min_clearance"] >= tm.hard_m
    for p, q in zip(path[:-1], path[1:]):
        assert tm.segment_cost(p, q)[0] is not None
    # and it costs more than the blocked straight move would have
    assert info["cost"] > 1.2 / tm.vmax


def test_a_query_sphere_blocks_and_the_carried_fruit_counts():
    tm = _map()
    a, b = np.array([0.3, -1.6, 1.6, 0.6]), np.array([-0.3, -1.6, 1.6, 0.6])
    mid = K.jaw_position(0.5 * (a + b), GL)
    assert tm.segment_cost(a, b)[0] is not None
    assert tm.segment_cost(a, b, spheres=[(mid, 0.03)])[0] is None
    path, info = tm.plan(a, b, spheres=[(mid, 0.03)])
    assert path is not None and len(path) >= 3 and info["blocked_nodes"] > 0
    # a point obstacle just beyond the jaw: free with an empty jaw, not with a fruit in it
    q = np.array([0.0, -1.6, 1.6, 0.6])
    ahead = K.jaw_position(q, GL) + 0.045 * K.tool_axis(q)
    tm2 = _map(cloud=ahead[None, :] + np.zeros((1, 3)))
    assert tm2.clearance(q) > 0.0
    assert tm2.clearance(q, carry_r=0.05) < 0.0


def test_goal_deep_inside_an_obstacle_is_refused_with_the_reason():
    q = np.array([0.0, -1.6, 1.6, 0.6])
    inside = K.fkine(q)[:3, 3] + 0.5 * GL * K.tool_axis(q)      # middle of the tool body
    blob = inside + np.random.default_rng(0).normal(0.0, 0.002, (200, 3))
    tm = _map(cloud=blob)
    assert tm.clearance(q) < -0.015
    path, info = tm.plan(np.array([-1.0, -1.6, 1.6, 0.6]), q, start_relax_m=0.01)
    assert path is None and "deeper than start_relax_m" in info["why"]
    # within the relaxation the same goal is reachable: a leg may end in contact
    path, info = tm.plan(np.array([-1.0, -1.6, 1.6, 0.6]), q, start_relax_m=0.03)
    assert path is not None


def test_soft_surfaces_cost_but_do_not_forbid():
    sheet = _wall_cloud(-0.4, z1=0.6)
    hard = _map(cloud=sheet, steps=(13, 7, 8, 7))
    soft = _map(soft_cloud=sheet, steps=(13, 7, 8, 7))
    a, b = np.array([0.2, -1.2, 1.4, 0.9]), np.array([-1.0, -1.2, 1.4, 0.9])
    assert hard.segment_cost(a, b)[0] is None
    c_soft, _ = soft.segment_cost(a, b)
    free = _map(steps=(13, 7, 8, 7)).segment_cost(a, b)[0]
    assert c_soft is not None and c_soft > free


def test_an_end_pose_relaxation_does_not_reach_along_the_segment():
    """Pilot 1, pick 1: the start pose sat 22.6 mm inside the model, and the
    whole end segment was allowed that much -- including 0.5 rad farther on,
    where it crossed the bucket rim at -7 mm and the arm stopped on it."""
    tm = _map()
    a, b = np.array([0.5, -1.6, 1.6, 0.6]), np.array([-0.5, -1.6, 1.6, 0.6])
    def beyond_tip(q, pen, r_obs=0.015):
        """A sphere the tool's last body sphere enters by `pen`, straight ahead of it."""
        c = tm.body.spheres(q)
        i = int(np.argmax(c @ K.tool_axis(q)))            # the sphere nearest the tip
        return c[i] + K.tool_axis(q) * (tm.body.radii[i] + r_obs - pen), r_obs
    # obstacle 1 is entered by 10 mm at the start pose
    near = beyond_tip(a, 0.010)
    # obstacle 2 sits on the sweep, 0.6 rad along, and is entered by only 5 mm
    mid_q = a + (b - a) * 0.6
    far = beyond_tip(mid_q, 0.005)
    d_start = tm.clearance(a, spheres=[near, far])
    d_mid = tm.clearance(mid_q, spheres=[near, far])
    assert d_start == pytest.approx(-0.010, abs=1e-6) and d_mid == pytest.approx(-0.005, abs=1e-6)
    relax = min(tm.hard_m, d_start) - 1e-6
    # the start's relaxation covers leaving the start ...
    assert tm.segment_cost(a, a + (b - a) * 0.15, spheres=[near, far], relax_a=relax)[0] is not None
    # ... but not the second obstacle, although it is entered less deeply
    assert tm.segment_cost(a, b, spheres=[near, far], relax_a=relax)[0] is None
    path, info = tm.plan(a, b, spheres=[near, far])
    assert path is not None and len(path) >= 3
    ok, worst, at = tm.check_trajectory(TM.retime(path, 0.68, 20.0, 0.1)[0], spheres=[near, far])
    assert ok, (worst, at)


def test_check_trajectory_flags_a_sweep_through_an_obstacle():
    tm = _map()
    a, b = np.array([0.3, -1.6, 1.6, 0.6]), np.array([-0.3, -1.6, 1.6, 0.6])
    traj, _ = TM.retime([a, b], 0.68, 20.0, 0.4)
    assert tm.check_trajectory(traj)[0]
    mid = K.jaw_position(0.5 * (a + b), GL)
    ok, worst, at = tm.check_trajectory(traj, spheres=[(mid, 0.03)])
    assert not ok and worst < 0.0 and 0 < at < len(traj) - 1
