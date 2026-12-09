"""D-98: settled_at, the settle-time placement criterion."""
import math

from ua_ibvs_sim.grasp_scoring import settled_at

W, TOL = 0.5, 0.002


Z0, Z_REST, G = 0.2, 0.084, 9.81
T_LAND = math.sqrt(2.0 * (Z0 - Z_REST) / G)       # 0.154 s


def _fall_then_rest(dt=0.05, t_end=2.0):
    out, t = [], 0.0
    while t <= t_end + 1e-9:
        z = max(Z_REST, Z0 - 0.5 * G * t * t)
        out.append((round(t, 3), (0.0, 0.0, z)))
        t += dt
    return out


def test_rest_after_fall_settles_one_window_after_landing():
    s = _fall_then_rest()
    ts = settled_at(s, W, TOL)
    assert ts is not None and abs(ts - (T_LAND + W)) <= 0.05 + 1e-9   # one sample period


def test_slow_roll_above_tol_per_window_never_settles():
    # 5 mm/s: 2.5 mm per 0.5 s window > 2 mm
    s = [(0.05 * i, (0.005 * 0.05 * i, 0.0, 0.084)) for i in range(60)]
    assert settled_at(s, W, TOL) is None


def test_roll_below_tol_settles():
    # 3 mm/s: 1.5 mm per window
    s = [(0.05 * i, (0.003 * 0.05 * i, 0.0, 0.084)) for i in range(60)]
    assert settled_at(s, W, TOL) is not None


def test_too_short_record_is_not_settled():
    s = [(0.05 * i, (0.0, 0.0, 0.084)) for i in range(5)]
    assert settled_at(s, W, TOL) is None


def test_bounce_delays_settle():
    s = _fall_then_rest()
    s = [(t, (p[0], p[1], p[2] + (0.01 if abs(t - 0.4) < 1e-6 else 0.0))) for t, p in s]
    ts = settled_at(s, W, TOL)
    assert ts is not None and ts >= 0.4 + W - 1e-9
