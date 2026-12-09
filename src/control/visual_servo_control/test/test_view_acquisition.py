"""grasp_sequencer view acquisition (user decision 2026-10-28): a target not in
the current frame gets the camera moved back to the pose its scan saw it from
before the coarse leg, and the loss window runs from ARRIVAL. plantfix pp_*:
picks 3 and 4 went for fruit out of view and the PBVS leg, which only moves on
detections of the locked target, never moved."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("rclpy")
from visual_servo_control import grasp_sequencer_node as G  # noqa: E402


@pytest.fixture(autouse=True)
def _rclpy_running(monkeypatch):
    monkeypatch.setattr(G.rclpy, "ok", lambda: True)    # no rclpy.init() here


def seq(frames, plan_ok=True, exec_ok=True):
    """`frames`: (sim time from which it is the latest frame, target ids)."""
    s = object.__new__(G.Sequencer)
    s.t, s.moves, s.stages, s.starts = 0.0, [], [], []
    s.view_reacquire_timeout_s = 3.0
    s.view_start_clamp_rad = np.radians(3.0)
    s.view_reacquire_gate_m = 0.03
    s.approach_body_clearance = False       # test_approach_clearance.py
    s._current_target = None
    s.q = np.array([0.0, -1.5, 1.0, 0.5, 0.0])

    class AP:
        """The latest perception frame at the current sim time."""
        def tick(self, now):
            pass

        @property
        def latest(self):
            cur = [f for f in frames if f[0] <= s.t]
            if not cur:
                return None
            ids = cur[-1][1]
            # an id may carry its base-frame point: (id, (x, y, z))
            return NS(stamp=cur[-1][0], targets={
                (i[0] if isinstance(i, tuple) else i): {"detection": dict(
                    table_frame_valid=isinstance(i, tuple),
                    table_x_m=i[1][0] if isinstance(i, tuple) else 0.0,
                    table_y_m=i[1][1] if isinstance(i, tuple) else 0.0,
                    table_z_m=i[1][2] if isinstance(i, tuple) else 0.0)} for i in ids})
    s.ap = AP()
    s._update_perception = lambda: None
    s._now = lambda: s.t
    s._sleep = lambda dt: setattr(s, "t", s.t + dt)
    s._set_stage = lambda name, detail="": s.stages.append(name)

    def plan(q, what, q_start=None):
        s.starts.append(q_start)
        return ([q], 1.0, "ok") if plan_ok else (None, 0.0, "%s: planner refused" % what)

    def execute(traj):
        s.moves.append(traj[-1])
        s.t += 2.0                          # the move takes 2 s sim
        return (True, "ok") if exec_ok else (False, "guard refused")
    s._plan_to, s._execute = plan, execute
    return s


CAND = dict(id=3, xyz=np.array([0.258, -0.133, 0.127]), seen_q=np.array([0.0, -2.1, 2.7, 1.4]))


def test_a_target_in_view_needs_no_move():
    s = seq([(0.0, [3, 0])])
    ok, why = s._acquire_view(CAND)
    assert ok and "in view" in why and not s.moves


def test_an_out_of_view_target_is_looked_for_from_its_scan_pose_and_reacquired():
    s = seq([(0.0, [0, 1]), (2.5, [0, 3])])      # back in a frame 0.5 s after arrival
    ok, why = s._acquire_view(CAND)
    assert ok and "re-acquired" in why
    assert np.allclose(s.moves[0], CAND["seen_q"]) and s.stages == ["view_acquisition"]


def test_the_loss_window_runs_from_arrival_not_during_the_move():
    """Lost only view_reacquire_timeout_s after ARRIVAL: the 2 s move does not
    count, so a target first seen 2.9 s after arrival is still acquired."""
    s = seq([(0.0, [0]), (4.9, [3])])
    ok, why = s._acquire_view(CAND)
    assert ok, why
    s = seq([(0.0, [0])])
    ok, why = s._acquire_view(CAND)
    assert not ok and why.startswith("target 3 lost") and s.t >= 2.0 + 3.0


def test_a_refused_view_move_is_reported_with_its_reason():
    ok, why = seq([(0.0, [0])], plan_ok=False)._acquire_view(CAND)
    assert not ok and "planner refused" in why
    ok, why = seq([(0.0, [0])], exec_ok=False)._acquire_view(CAND)
    assert not ok and "guard refused" in why


def test_a_start_slightly_past_the_planner_bounds_is_clamped_into_them():
    """pp_a2: base_x -135.6 deg against the planner's -135.0 refused the move
    at its own start. Up to view_start_clamp_deg the plan starts clamped."""
    lo = G.K.JOINT_BOUNDS[1, 0]
    s = seq([(0.0, [0]), (2.5, [3])])
    s.q = np.array([0.0, lo - np.radians(0.6), 1.0, 0.5, 0.0])
    ok, why = s._acquire_view(CAND)
    assert ok, why
    assert s.starts[0][1] == pytest.approx(lo)
    s = seq([(0.0, [0])])
    s.q = np.array([0.0, lo - np.radians(5.0), 1.0, 0.5, 0.0])
    ok, why = s._acquire_view(CAND)
    assert not ok and "outside the planner's joint bounds" in why and not s.moves


def test_a_fruit_back_under_a_new_track_id_is_reacquired_by_3d_position():
    """pp_a3: tracks 3 and 4 came back as 21 and 22; the old ID never returns."""
    near = (CAND["xyz"] + np.array([0.012, -0.008, 0.004])).tolist()   # 1.5 cm off
    far = (CAND["xyz"] + np.array([0.06, 0.0, 0.0])).tolist()          # a neighbour
    s = seq([(0.0, [0]), (2.5, [(22, near), (30, far)])])
    cand = dict(CAND)
    ok, why = s._acquire_view(cand)
    assert ok and "re-acquired as track 22" in why
    assert cand["id"] == 22 and s.ap.locked == 22 and s._current_target == 22
    s = seq([(0.0, [0]), (2.5, [(30, far)])])
    ok, why = s._acquire_view(dict(CAND))
    assert not ok and "lost" in why             # 6 cm is another fruit, not this one


def test_a_sliver_is_looked_at_again_and_skipped_only_if_it_stays_one():
    """User decision 2026-10-28: a target under half the expected radius gets
    a viewpoint move (the coarse leg to the standoff) before it is skipped."""
    s = seq([(0.0, [])])
    s.min_target_radius_fraction, s._fruit_radius_m = 0.5, 0.0273
    s._get_detection_attr = lambda d, k, default=None: d.get(k, default)
    assert s._sliver(7, {"long_axis_m": 0.0128}) and not s._sliver(7, {"long_axis_m": 0.050})
    s.ap.locked = 7

    class Frame:
        stamp, targets = 1.0, {7: {"detection": {"long_axis_m": 0.046}}}
    type(s.ap).latest = property(lambda self_: Frame)
    ok, why = s._sliver_check(dict(CAND, sliver="was 6.4 mm"))
    assert ok and "no longer a sliver" in why
    Frame.targets = {7: {"detection": {"long_axis_m": 0.0128}}}
    ok, why = s._sliver_check(dict(CAND, sliver="was 6.4 mm"))
    assert not ok and "still a sliver" in why
    s.min_target_radius_fraction = 0.0
    assert s._sliver(7, {"long_axis_m": 0.001}) is None        # rule off
