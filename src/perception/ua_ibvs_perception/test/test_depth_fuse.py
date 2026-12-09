"""Unit tests for the two range branches and their fusion.

Pure numpy, no ROS.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))

from ua_ibvs_perception import depth_fuse as DF  # noqa: E402

# The sim's measured intrinsic. camera_info_node synthesises 349.23 from the
# renderer's own hfov; inverting the plugin's depth cloud over 165115 pixels
# measured 348.68. Either is fine here -- the tests are exact inversions.
FX = 349.23
R_FRUIT = 0.020


# ---------------------------------------------------------------------------
# radius branch
# ---------------------------------------------------------------------------
def test_radius_range_inverts_the_projection_exactly():
    """r = fx*R/Z must round-trip to Z. Hand-computed, not fitted."""
    Z = 0.22
    r_px = FX * R_FRUIT / Z
    assert DF.radius_range(r_px, FX, R_FRUIT) == pytest.approx(Z, rel=1e-12)


def test_radius_range_is_finite_at_zero_radius():
    """A degenerate blob must not divide by zero."""
    assert np.isfinite(DF.radius_range(0.0, FX, R_FRUIT))


def test_radius_sigma_is_dominated_by_fruit_size_spread():
    """The honest cost of the radius branch, asserted rather than asserted-in-prose.

    At the shipped config (R = 20 mm, sigma_R = 4 mm -> 20% relative) the
    fruit-size term should dominate a sub-pixel radius uncertainty. A 20% size
    spread puts ~20% on the range no matter how clean the image is.
    """
    Z = 0.22
    r_px = FX * R_FRUIT / Z
    sig = DF.radius_range_sigma(r_px, FX, R_FRUIT, sigma_r_px=0.5,
                                sigma_fruit_radius_m=0.004)
    assert sig / Z == pytest.approx(0.20, abs=0.02)


def test_radius_sigma_grows_with_pixel_noise():
    Z = 0.22
    r_px = FX * R_FRUIT / Z
    a = DF.radius_range_sigma(r_px, FX, R_FRUIT, 0.5, 0.004)
    b = DF.radius_range_sigma(r_px, FX, R_FRUIT, 5.0, 0.004)
    assert b > a


# ---------------------------------------------------------------------------
# stereo branch
# ---------------------------------------------------------------------------
def _disk_depth(shape, u, v, r, z, bg=np.nan):
    d = np.full(shape, bg, dtype=np.float32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    d[((xx - u) ** 2 + (yy - v) ** 2) <= r ** 2] = z
    return d


def test_masked_depth_recovers_a_constant_patch():
    d = _disk_depth((360, 640), 320, 180, 30, 0.35)
    z, sig, n, why = DF.masked_depth(d, 320, 180, 30)
    assert why == "ok"
    assert z == pytest.approx(0.35)
    assert n > 100
    assert sig > 0.0          # floored, never exactly zero


def test_masked_depth_rejects_outliers():
    """A few background pixels surviving the mask must not move the answer.

    This is why the estimator is median + MAD and not mean + stddev: a leaf or
    a pedestal pixel is an arbitrarily large outlier and a mean would follow it.
    """
    d = _disk_depth((360, 640), 320, 180, 30, 0.35)
    d[180, 300:310] = 8.0     # far-field spikes inside the disk
    z, _sig, _n, why = DF.masked_depth(d, 320, 180, 30, z_max=20.0)
    assert why == "ok"
    assert z == pytest.approx(0.35, abs=1e-3)


def test_masked_depth_reports_the_floor_with_numbers():
    """Below the camera's stereo floor the branch must fail LOUDLY and countably.

    The message has to carry the measured counts and the threshold -- a bare
    'no depth' is not admissible under the workspace logging convention. The
    floor is read from gemini305.yaml, so the test places the disk at 60 % of
    whatever the spec says rather than at a number that goes stale.
    """
    floor = DF.stereo_depth_floor_m()
    d = _disk_depth((360, 640), 320, 180, 30, 0.6 * floor)   # inside the floor
    z, sig, n, why = DF.masked_depth(d, 320, 180, 30)
    assert z is None and sig is None and n < 5
    assert "below the %.2f m stereo floor" % floor in why
    assert "0/" in why or "valid depth px" in why


def test_masked_depth_handles_a_blob_off_the_edge():
    d = _disk_depth((360, 640), 320, 180, 30, 0.35)
    z, _sig, _n, why = DF.masked_depth(d, -50, 180, 30)
    assert z is None
    assert "outside" in why


def test_masked_depth_all_nan_is_reported_not_crashed():
    d = np.full((360, 640), np.nan, dtype=np.float32)
    z, _sig, n, why = DF.masked_depth(d, 320, 180, 30)
    assert z is None and n == 0
    assert "valid depth px" in why


# ---------------------------------------------------------------------------
# fusion
# ---------------------------------------------------------------------------
def test_fuse_is_inverse_variance_weighted():
    """Hand-computed. z=(0.20/0.001^2 + 0.30/0.002^2)/(1/0.001^2+1/0.002^2)."""
    z, sig, src, _note = DF.fuse(0.20, 0.001, 0.30, 0.002)
    ws, wr = 1.0 / 0.001 ** 2, 1.0 / 0.002 ** 2
    assert src == "FUSED"
    assert z == pytest.approx((ws * 0.20 + wr * 0.30) / (ws + wr))
    assert sig == pytest.approx(np.sqrt(1.0 / (ws + wr)))
    # Fusing two estimates can only reduce the variance.
    assert sig < 0.001


def test_fuse_reports_the_disagreement_with_both_values():
    """The gap between branches is the only direct evidence about fruit size.

    It has to appear in the note with BOTH values, or it is undiagnosable
    after the fact.
    """
    _z, _sig, _src, note = DF.fuse(0.20, 0.001, 0.30, 0.002)
    assert "gap=0.1000" in note
    assert "stereo=0.2000" in note and "radius=0.3000" in note


def test_fuse_falls_through_to_the_radius_branch_below_the_floor():
    """The whole reason IBVS survives closer than PBVS on this rig."""
    z, sig, src, note = DF.fuse(None, None, 0.155, 0.031)
    assert src == "RADIUS"
    assert z == pytest.approx(0.155)
    assert sig == pytest.approx(0.031)
    assert "stereo branch unavailable" in note


def test_fuse_with_nothing_is_unknown_not_zero():
    z, sig, src, note = DF.fuse(None, None, None, None)
    assert z is None and sig is None
    assert src == "UNKNOWN"
    assert "no range" in note
