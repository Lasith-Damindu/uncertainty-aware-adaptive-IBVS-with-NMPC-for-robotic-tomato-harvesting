import pytest
from tomato_detector.deferred_frames import DeferredFrames


def queue(capacity=2):
    return DeferredFrames(capacity, .25, 15., .05)


def missing(_):
    return None


def test_tf_arrives_after_callback_exact_is_used_without_blocking():
    q = queue()
    q.add("frame", 1., 0.)
    assert q.poll(1., 0., missing, missing) is None
    # Two WALL seconds for only 6 ms SIM progress, below the source-age budget.
    result = q.poll(1.006, 2., lambda m: "exact_matrix", missing)
    assert result[1:] == ("exact_matrix", "exact", 1.)
    assert q.metrics()["tf_exact_percent"] == 100.


def test_missing_tf_expires_cleanly_in_ros_time():
    q = queue()
    q.add("frame", 1., 0.)
    assert q.poll(1.3, 1., missing, missing)[2] == "missing"
    assert not q.pending and q.metrics()["tf_missing"] == 1


def test_paused_clock_wall_watchdog_expires_without_queue_growth():
    q = queue()
    q.add("frame", 1., 0.)
    assert q.poll(1., 15., missing, missing)[2] == "missing"
    assert not q.pending


def test_latest_tf_is_only_used_after_expiry_and_with_bounded_skew():
    q = queue()
    q.add("frame", 1., 0.)
    latest = lambda _: ("recent", .996)
    assert q.poll(1.1, .1, missing, latest) is None
    assert q.poll(1.3, .2, missing, latest)[1:] == ("recent", "fallback_latest", .996)


@pytest.mark.parametrize("stamp", [.2, 9.6, float("nan")])
def test_arbitrarily_old_or_future_latest_is_never_used(stamp):
    q = queue()
    q.add("frame", 1., 0.)
    result = q.poll(1.3, 1., missing, lambda _: ("bad", stamp))
    assert result[1:] == (None, "missing", None)


@pytest.mark.parametrize("capacity", [1, 2])
def test_newest_frames_bound_latency_and_do_not_replay_old_observations(capacity):
    q = queue(capacity)
    for t in range(100):
        q.add(str(t), float(t), float(t))
        assert len(q.pending) <= capacity
    result = q.poll(99., 99., lambda m: "matrix", missing)
    assert result[0].message == "99" and not q.pending
    assert q.metrics()["tf_pending_dropped"] == 99


def test_two_slots_can_use_older_exact_while_newest_waits():
    q = queue()
    q.add("older", 1., 0.)
    q.add("newer", 1.1, .1)
    result = q.poll(1.1, .1, lambda m: "matrix" if m == "older" else None, missing)
    assert result[0].message == "older"
    assert q.pending[0].message == "newer"


def test_clock_jump_clears_old_epoch():
    q = queue()
    q.add("old", 10., 0.)
    q.poll(10., 0., missing, missing)
    assert q.poll(1., 1., missing, missing) is None
    assert not q.pending
    q.add("new", 1., 1.)
    assert q.poll(1., 1., lambda _: "matrix", missing)[0].message == "new"


def test_out_of_order_arrival_cannot_evict_newest_image():
    q = queue(1)
    q.add('new', 2., 0.)
    q.add('late', 1., 1.)
    assert q.pending[0].message == 'new'
    assert q.metrics()['tf_pending_dropped'] == 1


@pytest.mark.parametrize("args", [(3, .2, 15., .05), (1, 0, 15., .05),
    (1, .2, float("nan"), .05), (1, .2, 15., .3)])
def test_invalid_queue_settings_fail_at_startup(args):
    with pytest.raises(ValueError):
        DeferredFrames(*args)
