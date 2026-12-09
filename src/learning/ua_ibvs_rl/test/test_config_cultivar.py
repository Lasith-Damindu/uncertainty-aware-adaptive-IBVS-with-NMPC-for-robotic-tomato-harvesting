"""The analytic env's size prior is the cultivar's (readiness T1.6)."""
import pytest

from ua_ibvs_rl import config as C


def test_prior_and_spread_follow_the_cultivar():
    from visual_servo_core import cultivar
    R = cultivar.fruit_radius_m()
    cfg, _ = C.load()
    assert cfg["base"]["ibvs"]["fruit_radius_m"] == pytest.approx(R)
    lo, hi = cfg["randomise"]["fruit_radius_m"]
    # the former [0.016, 0.026] around a 0.020 prior, kept relative
    assert lo == pytest.approx(0.8 * R) and hi == pytest.approx(1.3 * R)
    assert "fruit_radius_rel" not in cfg["randomise"]
