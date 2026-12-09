"""servo_law.gain is exactly the arithmetic that was inline in ibvs_node."""
import itertools
import math

import pytest

from visual_servo_control import servo_law


def former_inline(e_norm, dt, r_px, lam, lam_0, lam_inf, lam_dot_0, adaptive, step_frac):
    """ibvs_node._tick before the extraction, verbatim (self.* -> arguments)."""
    if adaptive and lam_0 is not None and lam_inf is not None and lam_dot_0 is not None:
        lam_diff = lam_0 - lam_inf
        if lam_diff > 1e-6:
            exponent = -(lam_dot_0 / lam_diff) * e_norm
            lam_adaptive = lam_diff * math.exp(exponent) + lam_inf
        else:
            lam_adaptive = lam_inf
        if dt > 1e-6:
            lam_eff = min(lam_adaptive, step_frac * r_px / (max(e_norm, 1e-6) * dt))
        else:
            lam_eff = lam_adaptive
    else:
        lam_eff = lam
        if e_norm > 1e-6 and dt > 1e-6:
            lam_eff = min(lam, step_frac * r_px / (e_norm * dt))
    return lam_eff


@pytest.mark.parametrize("adaptive", [True, False])
def test_identical_on_a_grid(adaptive):
    for e, dt, r, lam_inf, sf in itertools.product(
            [0.0, 0.5, 3.0, 20.0, 150.0], [0.0, 1 / 12, 0.25], [10.0, 41.0],
            [0.5, 1.0, 2.0, 5.0], [0.2, 0.4, 0.8]):
        args = (e, dt, r, 3.0, 5.0, lam_inf, 10.0, adaptive, sf)
        assert servo_law.gain(*args) == former_inline(*args)


def test_large_error_tends_to_lambda_inf_small_to_lambda_0():
    assert servo_law.gain(1e3, 0.0, 40.0, 3.0, 5.0, 1.0, 10.0, True, 0.4) == pytest.approx(1.0)
    assert servo_law.gain(1e-9, 0.0, 40.0, 3.0, 5.0, 1.0, 10.0, True, 0.4) == pytest.approx(5.0)
