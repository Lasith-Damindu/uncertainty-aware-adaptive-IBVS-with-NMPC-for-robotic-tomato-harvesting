"""T3.6: the servo's prediction age limit is derived, not chosen."""
import math

import pytest

from visual_servo_control import params as P


def test_max_prediction_age_keeps_the_error_inside_the_band():
    px_tol, accel = P.SPEC["pixel_tol"][1], P.SPEC["kf_accel_px_s2"][1]
    t = math.sqrt(2.0 * px_tol / accel)
    assert 0.5 * accel * t * t == pytest.approx(px_tol)
    assert t == pytest.approx(0.173, abs=1e-3)       # about one frame at 6 Hz


def test_flag_is_off_by_default_and_mapped():
    assert P.SPEC["target_retention"][1] is False
    assert P.ATTR["target_retention"] == "target_retention"
