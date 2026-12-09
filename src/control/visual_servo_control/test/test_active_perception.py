import numpy as np
import pytest

from visual_servo_control.active_perception import Frame, Policy, configuration, pattern


def policy(**config):
    p = Policy(configuration(config))
    p.detect(0.)
    return p


def feed(p, t, tracks=0, accepted=(), clusters=0):
    return p.feed(Frame(t, tracks, tracks, clusters, {i: object() for i in accepted}),
                  t, lambda ds: min(ds), lambda _: True)


def no_targets(p, tracks=0):
    for n in range(p.c.no_target_frames):
        feed(p, (n+1)*.1, tracks)


def approach():
    p = policy()
    feed(p, .1, 1, (7,))
    p.go("approach")
    return p


def test_01_below_threshold_stays_detect():
    p = policy()
    for n in range(p.c.no_target_frames-1):
        feed(p, (n+1)*.1)
        assert p.state == "detect"


def test_02_no_tracks_starts_global():
    p = policy()
    no_targets(p)
    assert p.state == "global_search"


def test_03_rejected_tracks_start_local():
    p = policy()
    no_targets(p, 3)
    assert p.state == "local_search"


def test_04_accepted_local_selects_and_resets_counter():
    p = policy()
    no_targets(p, 3)
    feed(p, 1., 4, (7,))
    assert (p.state, p.locked, p.no_target) == ("select_target", 7, 0)


def test_05_invalid_pose_skips_and_continues():
    p = policy()
    no_targets(p, 3)
    first = p.next_view(1.)
    p.skipped("IK infeasible")
    second = p.next_view(1.1)
    assert p.state == "local_search" and p.index == 2
    assert second != first and p.failure == "IK infeasible"


def test_06_local_exhausted_starts_global():
    p = policy()
    no_targets(p, 3)
    for _ in range(p.c.max_local_search_poses):
        assert p.next_view(1.) is not None
    assert p.next_view(1.) is None
    assert p.state == "global_search" and p.index == 0


def test_07_global_exhaustion_recovers():
    p = policy()
    no_targets(p)
    for _ in range(p.c.max_global_search_poses):
        p.next_view(1.)
    p.next_view(1.)
    assert p.state == "recovery"


def test_08_brief_approach_loss_does_not_search():
    p = approach()
    feed(p, .2)
    p.tick(.3)
    assert p.state == "approach"
    feed(p, .4, 1, (7,))
    assert p.loss == 0 and p.locked == 7


def test_09_persistent_loss_reacquires_same_id():
    p = approach()
    for n in range(p.c.target_loss_frames):
        feed(p, .2+n*.1)
    assert p.state == "reacquire" and p.locked == 7


def test_10_recovered_locked_target_resumes():
    p = approach()
    p.start_search("reacquire", .2, "test")
    feed(p, .3, 1, (9,))
    assert p.state == "reacquire" and p.locked == 7
    feed(p, .4, 2, (7, 9))
    assert p.state == "approach" and p.loss == 0


def test_11_reacquire_exhaustion_requires_retreat_before_detect():
    p = approach()
    p.start_search("reacquire", .2, "test")
    for _ in range(p.c.max_reacquire_attempts):
        p.next_view(.3)
    p.next_view(.4)
    assert p.state == "retreat" and p.locked == 7
    # The runtime calls detect ONLY when the checked retreat succeeds.
    p.detect(.5)
    assert p.state == "detect" and p.locked is None


@pytest.mark.parametrize("state", ["grasp", "detach", "place"])
def test_12_critical_phases_never_search(state):
    p = approach()
    p.go(state)
    for n in range(20):
        feed(p, 1.+n*.1)
        p.tick(1.+n*.1)
        assert p.next_view(1.+n*.1) is None
    assert p.state == state


def test_13_release_return_then_detect():
    p = approach()
    p.go("place")
    p.released()
    assert p.state == "search_next" and 7 in p.completed
    p.detect(1.)
    assert (p.state, p.locked, p.no_target, p.index, p.reacquire_attempt) == ("detect", None, 0, 0, 0)
    feed(p, 1.1, 1, (7,))
    assert p.locked is None


def test_14_stale_pre_motion_frames_ignored():
    p = policy()
    no_targets(p)
    p.begin_view()
    assert not feed(p, 1., 1, (7,))
    p.settled(2.)
    assert not p.feed(Frame(1.9, targets={7: object()}), 2.1, min)
    assert not p.feed(Frame(2.1, targets={7: object()}), 3., min)
    assert p.state == "global_search"
    feed(p, 3.1, 1, (7,))
    assert p.state == "select_target"


def test_15_accepted_target_cancels_remaining_views_immediately():
    p = policy()
    no_targets(p)
    p.next_view(1.)
    feed(p, 1.1, 1, (7,))
    assert p.index < p.c.max_global_search_poses
    assert p.next_view(1.2) is None


def test_cluster_without_gate_tracks_starts_local():
    p = policy()
    for n in range(p.c.no_target_frames):
        feed(p, .1*(n+1), clusters=1)
    assert p.state == "local_search"


def test_duplicate_out_of_order_and_future_frames_do_not_vote():
    p = policy()
    feed(p, 1., 3)
    for _ in range(10):
        feed(p, 1., 3)
    assert not p.feed(Frame(2.), 1., min)
    assert not feed(p, .9, 3)
    assert p.no_target == 1


def test_sensor_silence_is_bounded_in_detect_and_approach():
    p = policy()
    p.tick(p.c.max_search_time_s)
    assert p.state == "recovery"
    p = approach()
    p.tick(.1+p.c.target_loss_timeout_s)
    assert p.state == "reacquire"


def test_final_verify_requires_new_multiframe_same_target():
    p = approach()
    p.final_verify(1.)
    feed(p, .9, 1, (7,))
    assert p.verify_count == 0
    for n in range(p.c.final_verify_frames-1):
        feed(p, 1.1+n*.1, 1, (7,))
        assert p.state == "final_verify"
    feed(p, 2., 1, (7,))
    assert p.state == "grasp"


def test_final_verify_bad_geometry_and_timeout_reacquire():
    p = approach()
    p.final_verify(1.)
    p.feed(Frame(1.1, targets={7: object()}), 1.1, min, lambda _: False)
    assert p.state == "reacquire"
    p.final_verify(2.)
    p.tick(2.+p.c.final_verify_timeout_s)
    assert p.state == "reacquire"


def test_reacquisition_gets_its_own_budget_and_times_out_while_observing():
    p = approach()
    p.start_search("reacquire", 100., "late approach loss")
    p.tick(100.1)
    assert p.state == "reacquire"
    p.tick(100.+p.c.max_search_time_s)
    assert p.state == "retreat"


def test_pattern_absolute_reproducible_bounded():
    c = configuration()
    assert pattern(c, "local_search") == pattern(c, "local_search")
    assert len(pattern(c, "global_search")) == c.max_global_search_poses
    assert np.max(np.linalg.norm(np.array(pattern(c, "local_search"))[:, :3], axis=1)) < c.max_search_cartesian_step_m
    assert np.max(np.abs(pattern(c, "reacquire"))) < np.max(np.abs(pattern(c, "local_search")))


@pytest.mark.parametrize("bad", [
    {"no_target_frames": 0}, {"max_global_search_poses": 10},
    {"search_motion_velocity_scale": 2.}, {"search_settle_time_s": -1.},
    {"local_search_step_y_m": float("nan")}, {"global_search_step_y_m": 1.},
    {"search_workspace_min_m": [1., 1., 1.]},
    {"local_search_enabled": False, "global_search_enabled": False},
    {"reacquire_retreat_m": 1.}, {"search_arrive_tol_rad": .2},
    {"no_target_frames": 2.5},
])
def test_invalid_configuration_rejected(bad):
    with pytest.raises(ValueError):
        configuration(bad)
