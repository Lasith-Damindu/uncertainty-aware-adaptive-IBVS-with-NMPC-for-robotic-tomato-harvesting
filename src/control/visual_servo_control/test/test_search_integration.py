"""Exercise wire joins, actual runtime methods, and the existing IK/FK planner.

ROS transport is unavailable in plain pytest. Runtime classes are compiled
from their real AST with message/clock/publisher dependencies injected; their
method bodies are not copied or replaced. Motion/sensor outcomes are fakes.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import vs_common as V
from visual_servo_control.active_perception import Policy, Frame, configuration, pattern
from visual_servo_control.perception_frames import FrameInbox, sensors_fresh
from visual_servo_control.search_motion import SearchPlanner, CollisionGuard, primitives_intersect


def wire(t=1., ids=(7,)):
    stamp = NS(sec=int(t), nanosec=int(round((t-int(t))*1e9)))
    msg = NS(header=NS(stamp=stamp), detections=[object() for _ in ids])
    meta = dict(schema_version=1, stamp=t, stamp_ns=stamp.sec*10**9+stamp.nanosec,
                base_frame="base_link", tf_stamp=t, depth_stamp=t,
                n_tracks=len(ids), n_candidates=len(ids), n_clusters=0,
                detection_track_ids=list(ids),
                tracks=[dict(id=i, state="ACCEPT", present=True) for i in ids])
    return msg, meta


@pytest.mark.parametrize("metrics_first", [True, False])
def test_wire_join_uses_source_stamp_and_ids_in_either_delivery_order(metrics_first):
    inbox = FrameInbox()
    msg, meta = wire(ids=(19, 7))
    first, second = ({"metrics": meta}, {"message": msg})
    if not metrics_first:
        first, second = second, first
    inbox.add(**first)
    assert inbox.drain() == []
    inbox.add(**second)
    frame, _, _ = inbox.drain()[0]
    assert list(frame.targets) == [19, 7]
    assert frame.targets[7]["detection"] is msg.detections[1]


def test_wire_join_never_pairs_different_images_or_coasting_ids():
    inbox = FrameInbox(capacity=4)
    msg, _ = wire(1.)
    _, meta = wire(2.)
    inbox.add(message=msg)
    inbox.add(metrics=meta)
    assert not inbox.drain()
    _, meta = wire(1.)
    meta["tracks"][0]["present"] = False
    inbox.add(metrics=meta)
    assert not inbox.drain()
    for t in range(3, 20):
        inbox.add(message=wire(float(t))[0])
    assert len(inbox.detections) == 4


@pytest.mark.parametrize("field", ["depth_stamp", "tf_stamp", "stamp"])
def test_sensor_freshness_rejects_missing_old_future_and_pre_settle(field):
    c = configuration()
    _, meta = wire(2.)
    assert sensors_fresh(meta, 2.1, c, after=1.9)[0]
    for bad in (None, 1., 3., float("nan")):
        damaged = dict(meta, **{field: bad})
        assert not sensors_fresh(damaged, 2.1, c, after=1.9)[0]


class ClearGuard:
    bounds = V.LIMITS.copy()
    velocity = np.full(5, 1.5)

    def __init__(self):
        self.calls = []

    def __call__(self, q):
        self.calls.append(q.copy())
        return True, "ok"


Q = np.array([0., -2.0995, 2.7322, 1.3708, 0.])


def planner(**overrides):
    guard = ClearGuard()
    return SearchPlanner(configuration(overrides), K.GRIPPER_LEN_DEFAULT, 20., guard)


def test_real_ik_relative_pattern_does_not_drift():
    p = planner()
    reference = Q.copy()
    offset = pattern(p.c, "local_search")[1]
    q, why = p.pose(reference, offset)
    assert q is not None, why
    np.testing.assert_allclose(K.jaw_position(q)-K.jaw_position(reference), offset[:3], atol=1e-7)
    np.testing.assert_array_equal(reference, Q)
    q_again, _ = p.pose(reference, offset)
    np.testing.assert_array_equal(q_again, q)


def test_real_planner_bounds_velocity_acceleration_camera_and_jaw():
    p = planner()
    q, _ = p.pose(Q, (0., .015, 0., 0.))
    plan, why = p.plan(Q, q)
    assert plan is not None, why
    traj, dt, vmax, amax = plan
    velocity = np.diff(traj, axis=0)/dt
    assert np.abs(velocity).max() <= vmax + 1e-9
    assert np.abs(np.diff(np.vstack([np.zeros(5), velocity, np.zeros(5)]), axis=0)/dt).max() <= amax+1e-9
    for f in (K.jaw_position, lambda x: V.camera_pose(x)[1]):
        xyz = np.array([f(q) for q in traj])
        assert np.linalg.norm(np.diff(xyz, axis=0), axis=1).max()/dt <= p.c.search_cartesian_velocity_mps+1e-9
    assert len(p.guard.calls) == len(traj)


def test_planner_refuses_collision_in_middle_of_path():
    p = planner()
    q, _ = p.pose(Q, (0., .015, 0., 0.))
    class Obstacle(ClearGuard):
        def __call__(self, point):
            if .4*q[0] < point[0] < .6*q[0]:
                return False, "collision"
            return True, "ok"
    p.guard = Obstacle()
    result, why = p.plan(Q, q)
    assert result is None and why == "collision"


@pytest.mark.parametrize("case, reason", [("workspace", "workspace"), ("step", "step"),
                                           ("singular", "singularity"), ("distance", "camera/fruit"),
                                           ("joint", "joint limit")])
def test_planner_safety_rejections(case, reason):
    opts = {"search_max_condition": 1.0} if case == "singular" else {}
    if case == "workspace":
        opts = {"search_workspace_max_m": [.1, .4, .4]}
    p = planner(**opts)
    goal, _ = p.pose(Q, (0., .015, 0., 0.))
    points = [V.camera_pose(Q)[1]] if case == "distance" else []
    if case == "step":
        goal[0] += 1.
    if case == "joint":
        p.guard.bounds = V.LIMITS.copy()
        p.guard.bounds[0, 1] = -.01
    result, why = p.plan(Q, goal, points)
    assert result is None and reason in why


def test_ik_failure_is_a_reason_not_an_exception():
    result, reason = planner().pose(Q, (10., 0., 0., 0.))
    assert result is None and "IK infeasible" in reason


def load_runtime():
    path = Path(__file__).resolve().parents[1]/"visual_servo_control/active_search_runtime.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    namespace = dict(np=np, K=K, V=V, rclpy=NS(ok=lambda: True),
                     PotatoDetectionArray=lambda: NS(header=None, detections=[]),
                     pattern=pattern, sensors_fresh=sensors_fresh)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["ActiveSearchRuntime"]


Runtime = load_runtime()


class Harness(Runtime):
    def __init__(self):
        self.t = 0.
        self.search_config = configuration()
        self.ap = Policy(self.search_config)
        self.ap.detect(0.)
        self.q, self._observation_q = Q.copy(), Q.copy()
        self._search_reference = self._reference_mode = None
        self._servo_owned = False
        self._planner = planner()
        self._latest_meta = wire(0.)[1]
        self._last_target_xyz = None
        self._joint_stamp = 0.
        self._joint_velocity = np.zeros(5)
        self._controller_ok, self._health_at = True, 0.
        self.rate_hz = 20.
        self.gripper_len = K.GRIPPER_LEN_DEFAULT
        self.commands, self.messages = [], []
        self.cmd = NS(publish=lambda *args: self.commands.append(args))
        self.next_frame = None

    def _now(self):
        return self.t

    def _sleep(self, dt):
        self.t += dt
        self._joint_stamp = self._health_at = self.t

    def _update_perception(self):
        if self.next_frame is not None:
            self.ap.feed(self.next_frame, self.t, min)
            self.next_frame = None

    def get_logger(self):
        return NS(info=self.messages.append, warning=self.messages.append)


def test_runtime_never_executes_search_during_critical_manipulation():
    h = Harness()
    for state in ("grasp", "detach", "place"):
        h.ap.go(state)
        ok, why = h._search_move(Q)
        assert not ok and "forbidden" in why
    assert not h.commands


def test_fruit_initialization_must_finish_before_any_search_motion():
    h = Harness()
    h.search_config = configuration({"search_require_fruit_field_ready": True})
    h._fruit_field_ready = False
    ok, why = h._search_health(sensors=False)
    assert not ok and "fruit initialization" in why
    h._fruit_field_ready, h._breaking_enabled = True, True
    assert h._search_health(sensors=False)[0]


def test_no_search_motion_before_the_pedicels_can_break():
    """v6 step 1: a pull made before the plant is static cannot detach the
    fruit, so with a fruit field the search waits for breaking_enabled."""
    h = Harness()
    h.search_config = configuration({"search_require_fruit_field_ready": True})
    h._fruit_field_ready, h._breaking_enabled = True, False
    ok, why = h._search_health(sensors=False)
    assert not ok and "breaking not enabled" in why
    h._breaking_enabled = True
    assert h._search_health(sensors=False)[0]
    h.search_config = configuration({"search_require_fruit_field_ready": True,
                                     "search_require_breaking_enabled": False})
    h._breaking_enabled = False
    assert h._search_health(sensors=False)[0]


def test_runtime_target_arriving_during_preflight_cancels_motion():
    h = Harness()
    h.ap.start_search("global_search", 0., "test")
    h.t = .1
    h.next_frame = Frame(.1, targets={7: object()})
    ok, why = h._search_move(Q)
    assert not ok and "cancelled" in why
    assert h.ap.state == "select_target" and not h.commands


def test_runtime_stale_controller_cannot_move():
    h = Harness()
    h.ap.start_search("global_search", 0., "test")
    h._controller_ok = False
    ok, why = h._search_move(Q)
    assert not ok and "controller" in why and not h.commands


def test_runtime_waits_for_measured_settling_and_discards_during_motion():
    h = Harness()
    h.ap.start_search("local_search", 0., "test")
    h.next_frame = Frame(.1, targets={7: object()})
    h.t = .1
    assert h._settle_search()
    assert h.ap.state == "local_search"
    assert h.ap.barrier >= h.search_config.search_settle_time_s
    assert h.commands and all(np.array_equal(cmd[0], cmd[1]) for cmd in h.commands)


def test_runtime_reacquire_exhaustion_retreats_before_unlock():
    h = Harness()
    h.ap.locked = 7
    h.ap.start_search("reacquire", 0., "test")
    h.ap.index = h.search_config.max_reacquire_attempts
    h._reference_mode = "reacquire"
    h._search_one_view()
    assert h.ap.state == "retreat" and h.ap.locked == 7
    assert h._return_observation()
    h.ap.detect(h._now())
    assert h.ap.state == "detect" and h.ap.locked is None


def test_runtime_invalid_candidate_is_logged_and_next_candidate_allowed():
    h = Harness()
    h.ap.start_search("local_search", 0., "test")
    h._planner.pose = lambda *args: (None, "IK infeasible")
    h._observe_view = lambda: None
    h._search_one_view()
    assert h.ap.state == "local_search" and h.ap.index == 1
    assert h.ap.failure == "IK infeasible"
    assert any("skipped: IK infeasible" in m for m in h.messages)


def test_safety_model_refuses_absent_scene():
    with pytest.raises(ValueError, match="plant geometry unavailable"):
        CollisionGuard("<robot/>", "", "", [0, 0, 0], [], .04, configuration())


def test_primitive_collision_checks_cylinder_not_just_its_bounding_box():
    a, b = np.eye(4), np.eye(4)
    b[:3, 3] = [.9, .9, 0.]
    cylinder = (a, np.array([1., 1., 1.]), True, False)
    box = (b, np.full(3, .05), False, False)
    assert not primitives_intersect(cylinder, box)
    b[:3, 3] = [.65, .65, 0.]
    assert primitives_intersect(cylinder, box)
    b[:3, 3] = [0., 0., 2.]
    assert not primitives_intersect(cylinder, box)


def test_runtime_executes_nonzero_safe_plan_and_zeros_on_completion():
    h = Harness()
    h.ap.start_search("local_search", 0., "test")
    h._record_executed = lambda: None
    goal, _ = h._planner.pose(Q, (0., .015, 0., 0.))
    def sleep(dt):
        if h.commands:
            old, new, step_dt = h.commands[-1]
            h.q = h.q + (new-old)/step_dt*dt
        h.t += dt
        h._joint_stamp = h._health_at = h.t
        h._latest_meta = wire(h.t)[1]
    h._sleep = sleep
    ok, why = h._search_move(goal)
    assert ok, why
    assert np.max(np.abs(h.q-goal)) < h.search_config.search_arrive_tol_rad
    assert any(not np.array_equal(old, new) for old, new, dt in h.commands)
    assert np.array_equal(h.commands[-1][0], h.commands[-1][1])
    commands = np.array([(new-old)/dt for old, new, dt in h.commands[:-1]])
    assert np.abs(commands).max() <= h.search_config.search_joint_velocity_rad_s*h.search_config.search_motion_velocity_scale + 1e-9
    assert np.abs(np.diff(commands, axis=0)*h.rate_hz).max() <= h.search_config.search_joint_acceleration_rad_s2*h.search_config.search_motion_acceleration_scale + 1e-9


def test_runtime_sensor_failure_during_motion_sends_zero():
    h = Harness()
    h.ap.start_search("local_search", 0., "test")
    h._record_executed = lambda: None
    goal, _ = h._planner.pose(Q, (0., .015, 0., 0.))
    def sleep(dt):
        h.t += dt
        h._controller_ok = False
    h._sleep = sleep
    ok, why = h._search_move(goal)
    assert not ok and "controller" in why
    assert h.commands and np.array_equal(h.commands[-1][0], h.commands[-1][1])


def test_final_verify_runtime_checks_depth_tf_radius_and_grasp_workspace():
    h = Harness()
    h._pregrasp_gap = .065
    h.ap.locked = 7
    h.ap.barrier = .5
    h.t = 1.
    xyz = K.jaw_position(h.q)+.065*K.tool_axis(h.q)
    d = NS(table_frame_valid=True, table_x_m=xyz[0], table_y_m=xyz[1], table_z_m=xyz[2])
    _, meta = wire(1.)
    meta.update(r_obs_min_mm=8., r_obs_max_mm=32.)
    meta['tracks'][0]['r_obs_mm'] = 20.
    target = dict(detection=d, metrics=meta)
    assert h._verify_locked(target)
    d.table_frame_valid = False
    assert not h._verify_locked(target)
    d.table_frame_valid = True
    meta['tf_stamp'] = .4
    assert not h._verify_locked(target)
    meta['tf_stamp'] = 1.
    meta['tracks'][0]['r_obs_mm'] = 40.
    assert not h._verify_locked(target)
    meta['tracks'][0]['r_obs_mm'] = 20.
    d.table_x_m += .1
    assert not h._verify_locked(target)


def test_servo_watchdog_sends_zero_for_empty_stale_and_stale_joints():
    path = Path(__file__).resolve().parents[1]/'visual_servo_control/servo_input_guard.py'
    functions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)]
    scope = dict(Bool=lambda **kw: NS(**kw))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), scope)
    output, states, ack = [], [], []
    node = NS(q=Q, rate_hz=20., converged=True, ok_count=5,
              input_joint_stamp=1., input_max_age=.6,
              cmd=NS(publish=lambda *args: output.append(args)),
              pub_conv=NS(publish=states.append), pub_enabled=NS(publish=ack.append),
              get_logger=lambda: NS(warning=lambda *args, **kwargs: None),
              get_clock=lambda: NS(now=lambda: NS(nanoseconds=10**9)),
              enabled=True, det=wire(1.)[0])
    assert scope['fresh'](node)
    node.det.detections = []
    assert not scope['fresh'](node)
    assert output and np.array_equal(output[-1][0], output[-1][1])
    assert states[-1].data is False
    node.det = wire(.1)[0]
    assert not scope['fresh'](node)
    node.det = wire(1.)[0]
    node.input_joint_stamp = .1
    assert not scope['fresh'](node)
    node.enabled = False
    scope['acknowledge'](node)
    assert ack[-1].data is False and node.last_ctrl_stamp is None


def test_full_worker_select_approach_verify_without_search_for_good_target():
    h = Harness()
    h.servo_timeout = 10.
    h.grip_open = .04
    h._send_grip = lambda _: None
    h.converged = False
    h._servo_switch = lambda enabled: (setattr(h, '_servo_owned', enabled) or True)
    moves = []
    h._search_one_view = lambda: moves.append(h.ap.state)
    transitions = []
    h.ap.transition = lambda old, new, why: transitions.append((old, new))
    def update():
        h.ap.feed(Frame(h.t, targets={7: object()}), h.t, min, lambda _: True)
        if h.ap.state == 'approach' and h._servo_owned:
            h.converged = True
    h._update_perception = update
    ok, why = h._perceive_and_approach()
    assert ok, why
    assert not moves
    assert ('select_target', 'approach') in transitions
    assert ('approach', 'final_verify') in transitions
    assert h.ap.state == 'grasp' and not h._servo_owned


def test_full_worker_no_target_terminates_and_stops():
    h = Harness()
    h.servo_timeout = 10.
    h.grip_open = .04
    h._send_grip = lambda _: None
    h._servo_switch = lambda enabled: (setattr(h, '_servo_owned', enabled) or True)
    h._planner.pose = lambda *args: (None, 'collision')
    def update():
        h.ap.feed(Frame(h.t), h.t, min)
    h._update_perception = update
    ok, _ = h._perceive_and_approach()
    assert not ok and h.ap.state == 'recovery'
    assert h.ap.index == h.search_config.max_global_search_poses
    assert h.commands and all(np.array_equal(a, b) for a, b, _ in h.commands)


def test_pbvs_invalid_depth_is_target_loss_even_if_gatebank_accepts():
    h = Harness()
    h.method = 'pbvs'
    h._latest_meta = h._latest_array = None
    h._completed_xyz = []
    h.inbox = FrameInbox()
    sent = []
    h.pub_locked = NS(publish=sent.append)
    h._search_debug = lambda: None
    h.ap.locked = 7
    h.ap.go('approach')
    for i in range(h.search_config.target_loss_frames):
        h.t = .1*(i+1)
        msg, meta = wire(h.t)
        msg.detections = [NS(table_frame_valid=False, table_x_m=0., table_y_m=0., table_z_m=0.)]
        h.inbox.add(message=msg)
        h.inbox.add(metrics=meta)
        Runtime._update_perception(h)
    assert h.ap.state == 'reacquire'
    assert sent and all(not msg.detections for msg in sent)
