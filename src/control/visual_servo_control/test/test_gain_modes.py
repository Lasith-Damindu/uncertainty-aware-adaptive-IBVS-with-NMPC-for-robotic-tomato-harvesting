"""Uncertainty gain consumption: live | replaced | gated (readiness T3.4, H3)."""
import math

import pytest

from visual_servo_control import gain_modes as GM

S = 1_000_000_000


def g(stamp=S, u=320.0, v=180.0, lam=0.35, chi2=2.0):
    return {"stamp_ns": stamp, "u": u, "v": v, "lambda_unc": lam,
            "lambda_min": 0.10, "lambda_max": 0.60, "chi2": chi2}


def test_gate_is_the_trackers_association_gate():
    assert GM.CHI2_GATE == pytest.approx(9.21, abs=0.01)


def test_match_needs_the_same_stamp_and_the_nearest_pixel():
    gains = [g(stamp=S - 1), g(u=330.0), g(u=400.0)]
    m = GM.match(gains, S, (328.0, 180.0), 30.0)
    assert m["u"] == 330.0
    assert GM.match(gains, S, (500.0, 180.0), 30.0) is None      # another fruit
    assert GM.match(gains, S + 1, (330.0, 180.0), 30.0) is None  # another frame


def test_live_ignores_the_uncertainty_gain():
    assert GM.apply("live", 1.7, g(lam=0.1, chi2=50.0))[0] == 1.7


def test_replaced_uses_lambda_unc_and_holds_without_it():
    assert GM.apply("replaced", 1.7, g(lam=0.35))[0] == pytest.approx(0.35)
    lam, note = GM.apply("replaced", 1.7, None)
    assert lam is None and "holding" in note


def test_gated_scales_only_inconsistent_frames():
    """Eq. (21): lambda_eff * lambda_unc / lambda_max when chi2 > 9.21."""
    assert GM.apply("gated", 2.0, g(lam=0.30, chi2=9.0))[0] == 2.0
    lam, note = GM.apply("gated", 2.0, g(lam=0.30, chi2=12.0))
    assert lam == pytest.approx(1.0) and "x0.500" in note
    assert GM.apply("gated", 2.0, g(chi2=math.nan))[0] == 2.0
    assert GM.apply("gated", 2.0, None)[0] == 2.0


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        GM.apply("sometimes", 1.0, g())
