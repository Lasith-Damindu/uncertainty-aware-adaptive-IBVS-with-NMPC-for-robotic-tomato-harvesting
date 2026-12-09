"""Injected errors, the pure parts (readiness T4.3)."""
import numpy as np
import pytest

from ua_ibvs_sim import injected_errors as IE


def test_hand_eye_error_is_seeded_and_bounded():
    a = IE.hand_eye_error(4, 0.003, 0.0349066)
    assert a == IE.hand_eye_error(4, 0.003, 0.0349066) != IE.hand_eye_error(5, 0.003, 0.0349066)
    xyz = [float(v) for v in a[0].split()]
    rpy = [float(v) for v in a[1].split()]
    assert max(abs(v) for v in xyz) <= 0.003 and max(abs(v) for v in rpy) <= 0.0349066


def test_frame_fate_depends_only_on_seed_and_stamp():
    f = [IE.frame_fate(1, s, 0.0, 0.15, 0.05) for s in range(0, 10_000_000_000, 1_000_000)]
    assert f == [IE.frame_fate(1, s, 0.0, 0.15, 0.05) for s in range(0, 10_000_000_000, 1_000_000)]
    drops = sum(d for d, _ in f)
    assert drops == pytest.approx(0.05 * len(f), rel=0.25)
    delays = [x for d, x in f if not d]
    assert 0.0 <= min(delays) and max(delays) <= 0.15
    assert np.mean(delays) == pytest.approx(0.075, abs=0.01)


def test_queue_never_reorders():
    q = IE.InOrderQueue()
    q.push(0.0, 0.15, "a")
    q.push(0.05, 0.0, "b")            # would overtake a
    assert q.pop_due(0.10) == []
    assert q.pop_due(0.15) == ["a", "b"]


def test_actuator_lag_reaches_the_command():
    act = IE.Actuator([0.05], [0.0])
    for _ in range(200):
        v = act.step([0.5], 0.01)
    assert v[0] == pytest.approx(0.5, abs=1e-6)
    act2 = IE.Actuator([0.05], [0.0])
    assert act2.step([0.5], 0.01)[0] == pytest.approx(0.1)        # dt/tau = 0.2


def test_backlash_swallows_motion_after_a_reversal():
    act = IE.Actuator([1e-6], [0.01])                 # no lag, 10 mrad play
    for _ in range(50):
        act.step([0.2], 0.01)                         # play taken up going +
    out = [act.step([-0.2], 0.01)[0] for _ in range(10)]
    # 0.002 rad per step: the first 4 steps (0.008 rad) are swallowed
    assert out[:4] == [0.0] * 4 and out[5] == pytest.approx(-0.2)
