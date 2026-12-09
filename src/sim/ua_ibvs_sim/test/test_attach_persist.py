"""D-95: weld confirmation judges drift that is HELD for drift_persist_s."""
from ua_ibvs_sim.grasp_attach_node import sustained_drift


def _trace(n=160, dt=0.05, base=0.0005):
    return [(i * dt, base) for i in range(n)]


def test_single_bad_pair_is_not_drift():
    s = _trace()
    s[40] = (s[40][0], 1.7219)          # the PP20 iteration-2 reading
    held, raw, t_raw, n = sustained_drift(s, 0.25)
    assert held < 0.003 and raw == 1.7219 and abs(t_raw - 2.0) < 1e-9 and n == 160


def test_fruit_that_left_the_jaw_is_drift():
    s = [(t, d if t < 3.0 else 0.4 + t) for t, d in _trace()]
    held, _, _, _ = sustained_drift(s, 0.25)
    assert held > 0.05


def test_settling_drift_is_kept_as_measured():
    s = [(t, min(0.007, 0.002 * t)) for t, _ in _trace()]
    held, _, _, _ = sustained_drift(s, 0.25)
    assert abs(held - 0.007) < 1e-9


def test_span_shorter_than_persist_gives_zero():
    assert sustained_drift([(0.0, 1.0), (0.1, 1.0)], 0.25)[0] == 0.0
