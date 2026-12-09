"""Unit tests for the confidence vector and the gain schedule.

Pure numpy, no ROS. Run with:
    python3 -m pytest src/ua_ibvs_perception/test -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))

from ua_ibvs_perception import uncertainty as U  # noqa: E402


# ---------------------------------------------------------------------------
# aggregate(): NaN means NOT MEASURED and must not become a neutral value
# ---------------------------------------------------------------------------
def test_aggregate_drops_nan_and_renormalises():
    """A missing component is dropped, not replaced by 0.5.

    This is the whole no-silent-fallback rule in one assertion. With three
    perfect components and one missing, the answer must be 1.0. If the missing
    one were substituted with a neutral 0.5 the answer would be dragged to
    0.825, and a fully-confident frame would throttle the gain for a reason
    that does not exist.
    """
    c, used, note = U.aggregate([1.0, float("nan"), 1.0, 1.0],
                                [0.30, 0.10, 0.30, 0.30])
    assert c == pytest.approx(1.0)
    assert used.tolist() == [True, False, True, True]
    assert "dropped 1/4" in note


def test_aggregate_renormalisation_is_exact():
    """Hand-computed: components (0.2, NaN, 0.8) weights (0.5, 0.2, 0.3).

        (0.5*0.2 + 0.3*0.8) / (0.5 + 0.3) = 0.34 / 0.8 = 0.425
    """
    c, _used, _note = U.aggregate([0.2, float("nan"), 0.8], [0.5, 0.2, 0.3])
    assert c == pytest.approx(0.425)


def test_aggregate_all_missing_is_nan_not_zero():
    """All-NaN is a degraded-mode event, not 'zero confidence'.

    Returning 0.0 would be a silent claim that the perception is definitely
    bad; returning 1.0 would be worse. NaN forces the caller to decide.
    """
    c, used, note = U.aggregate([float("nan")] * 3, [1.0, 1.0, 1.0])
    assert np.isnan(c)
    assert not used.any()
    assert note == "no component available"


def test_aggregate_zero_weight_component_is_ignored():
    """w_heatmap = 0.0 is the shipped config. It must contribute nothing."""
    c, used, _ = U.aggregate([1.0, 0.0, 1.0, 1.0],
                             [0.30, 0.00, 0.35, 0.35])
    assert c == pytest.approx(1.0)
    assert used.tolist() == [True, False, True, True]


def test_aggregate_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        U.aggregate([1.0, 1.0], [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# the declared detector surrogate
# ---------------------------------------------------------------------------
def test_surrogate_is_one_for_a_square_box():
    """A sphere images as a circle; a clean detection is square-boxed."""
    assert U.c_detector_surrogate(0, 0, 20, 20) == pytest.approx(1.0)


def test_surrogate_is_symmetric_under_transpose():
    """A 2:1 box must score the same as a 1:2 box.

    It is a shape-consistency test, and it cannot prefer one axis -- a blob
    clipped from the side and one clipped from below are equally suspect. This
    is why the surrogate uses |ln(w/h)| rather than a ratio.
    """
    wide = U.c_detector_surrogate(0, 0, 40, 20)
    tall = U.c_detector_surrogate(0, 0, 20, 40)
    assert wide == pytest.approx(tall)
    assert wide < 1.0


def test_surrogate_hand_computed():
    """k=2, w/h = 2 -> exp(-2*ln 2) = 0.25."""
    assert U.c_detector_surrogate(0, 0, 40, 20, k=2.0) == pytest.approx(0.25)


def test_surrogate_degenerate_box_is_nan():
    """A zero-area box is not measurable, so it reports NaN, not 0.0."""
    assert np.isnan(U.c_detector_surrogate(5, 5, 5, 12))


# ---------------------------------------------------------------------------
# c_depth and c_temporal
# ---------------------------------------------------------------------------
def test_c_depth_hits_one_over_e_at_the_reference():
    assert U.c_depth_from_sigma(0.010, 0.010) == pytest.approx(np.exp(-1.0))


def test_c_depth_is_monotone_decreasing():
    xs = [0.000, 0.002, 0.005, 0.010, 0.050]
    cs = [U.c_depth_from_sigma(x, 0.010) for x in xs]
    assert all(a > b for a, b in zip(cs, cs[1:]))


def test_c_depth_never_reaches_zero():
    """'The range is poor' is not the same statement as 'no measurement'.

    A zero here would zero the aggregate and stop the arm.
    """
    assert U.c_depth_from_sigma(10.0, 0.010) > 0.0


def test_c_temporal_anchored_at_the_association_gate():
    """A residual exactly on the 99% gate maps to exp(-1), by construction."""
    assert U.c_temporal_from_chi2(U.CHI2_2DOF_99) == pytest.approx(np.exp(-1.0))
    assert U.c_temporal_from_chi2(0.0) == pytest.approx(1.0)


def test_c_temporal_none_is_nan_not_perfect():
    """A brand-new track has no prediction to disagree with.

    Reporting 1.0 there would claim perfect agreement from no evidence.
    """
    assert np.isnan(U.c_temporal_from_chi2(None))


# ---------------------------------------------------------------------------
# the gain schedule
# ---------------------------------------------------------------------------
def test_lambda_linear_endpoints():
    assert U.schedule_lambda(0.0, 0.1, 0.6) == pytest.approx(0.1)
    assert U.schedule_lambda(1.0, 0.1, 0.6) == pytest.approx(0.6)
    assert U.schedule_lambda(0.5, 0.1, 0.6) == pytest.approx(0.35)


def test_lambda_nan_confidence_returns_the_safe_end():
    """Missing information must not produce the fast gain.

    lambda_max on a NaN would mean 'I know nothing, so drive hard'.
    """
    assert U.schedule_lambda(float("nan"), 0.1, 0.6) == pytest.approx(0.1)


def test_lambda_exponential_ignores_c_and_reads_the_trace():
    """The exponential mode is a SEPARATE claim: it never reads c.

    It tests whether the aggregation step buys anything over the raw
    covariance, so it must not silently depend on the aggregate.
    """
    hi = U.schedule_lambda(0.0, 0.1, 0.6, mode="exponential", kappa=0.02,
                           trace_sigma=0.0)
    lo = U.schedule_lambda(1.0, 0.1, 0.6, mode="exponential", kappa=0.02,
                           trace_sigma=500.0)
    assert hi == pytest.approx(0.6)
    assert lo < hi
    assert lo >= 0.1


def test_lambda_exponential_without_its_inputs_is_safe():
    assert U.schedule_lambda(1.0, 0.1, 0.6, mode="exponential") == pytest.approx(0.1)


# ---- readiness T2.5: a non-finite detector confidence is missing, not 1.0 ----

def test_nonfinite_detector_confidence_takes_the_minimum_gain():
    lam, note = U.frame_gain(0.55, float("nan"), True, 0.1)
    assert lam == pytest.approx(0.1) and "non-finite" in note
    assert U.frame_gain(0.55, float("inf"), True, 0.1)[0] == pytest.approx(0.1)


def test_finite_confidence_keeps_its_gain():
    assert U.frame_gain(0.55, 0.8, True, 0.1) == (0.55, "ok")


def test_coasting_frames_are_not_affected():
    """No detection this frame: the missing term is dropped by aggregate."""
    assert U.frame_gain(0.55, float("nan"), False, 0.1) == (0.55, "ok")


def test_flag_off_keeps_the_former_gain():
    assert U.frame_gain(0.55, float("nan"), True, 0.1, enabled=False) == (0.55, "ok")


def test_a_missing_detector_term_is_dropped_not_counted_as_one():
    """What the 1.0 substitution did to the aggregate, against dropping it."""
    w = [0.30, 0.00, 0.35, 0.35]
    dropped, _, note = U.aggregate([float("nan"), float("nan"), 0.4, 0.4], w)
    as_one, _, _ = U.aggregate([1.0, float("nan"), 0.4, 0.4], w)
    assert dropped == pytest.approx(0.4) and "dropped" in note
    assert as_one == pytest.approx(0.58)                 # inflated by the fake 1.0
