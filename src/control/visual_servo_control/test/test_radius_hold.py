"""Per-fruit radius held for the range hand-off (readiness T3.1, report H1)."""
import math

import numpy as np
import pytest

from visual_servo_control import params as P
from visual_servo_control import radius_hold as RH

FX = 320.0 / math.tan(math.radians(47.0))     # Gemini model: 94 deg HFOV at 640 px
PRIOR = 0.02735                               # cultivar d_eq/2


def image_of(R, z_centre, ray=(0.0, 0.0, 1.0)):
    """What the detector reports for a sphere: r px, and its pushed 3-D point."""
    ray = np.asarray(ray, float) / np.linalg.norm(ray)
    r_px = FX * R / z_centre
    # front surface along the ray, then the detector's push by ITS prior
    surface = ray * (z_centre - R) / ray[2]
    pushed = surface + PRIOR * surface / np.linalg.norm(surface)
    return r_px, pushed


@pytest.mark.parametrize("R", [0.0241, 0.02735, 0.0291])
@pytest.mark.parametrize("z", [0.12, 0.20, 0.30])
def test_eq19_recovers_the_true_radius_without_the_prior(R, z):
    r_px, pushed = image_of(R, z)
    z_s = RH.surface_range_from_centre_point(pushed, PRIOR)
    assert z_s == pytest.approx(z - R, abs=1e-12)
    assert RH.radius_from_depth(r_px, z_s, FX) == pytest.approx(R, rel=1e-12)


def test_off_axis_fruit_too():
    r_px, pushed = image_of(0.0241, 0.20, ray=(0.15, -0.10, 1.0))
    z_s = RH.surface_range_from_centre_point(pushed, PRIOR)
    # the surface point's optical-axis depth, not the centre's
    assert z_s == pytest.approx(0.20 - 0.0241, abs=1e-12)


def test_using_the_pushed_point_directly_would_leak_the_prior():
    """Why the push is undone: the naive r*|p|/fx is biased toward the prior."""
    R = 0.0241
    r_px, pushed = image_of(R, 0.20)
    naive = r_px * pushed[2] / FX
    assert naive - R == pytest.approx(r_px / FX * (PRIOR - R), rel=1e-6)
    assert naive - R == pytest.approx(3.9e-4, abs=1e-5)       # 1.6 % of R


def test_held_radius_removes_the_hand_off_range_bias():
    """At the 0.12 m hand-off the prior ranges a 24.1 mm fruit ~16 mm long."""
    R, z = 0.0241, 0.12
    r_px = FX * R / z
    assert FX * PRIOR / r_px - z == pytest.approx(0.0162, abs=2e-4)
    hold = RH.RadiusHold(PRIOR, 7, 0.004, 0.060)
    for zc in np.linspace(0.30, 0.18, 7):
        rp, pushed = image_of(R, zc)
        hold.offer(1, RH.radius_from_depth(
            rp, RH.surface_range_from_centre_point(pushed, PRIOR), FX))
    assert FX * hold.radius() / r_px - z == pytest.approx(0.0, abs=1e-9)


def test_prior_until_min_frames_then_the_median():
    hold = RH.RadiusHold(PRIOR, 3, 0.004, 0.060)
    hold.offer(5, 0.0240)
    hold.offer(5, 0.0242)
    assert hold.estimate() is None and hold.radius() == PRIOR
    hold.offer(5, 0.0500)                    # one bad depth sample
    assert hold.radius() == pytest.approx(0.0242)


def test_new_target_starts_over():
    hold = RH.RadiusHold(PRIOR, 1, 0.004, 0.060)
    hold.offer(1, 0.0241)
    assert hold.radius() == pytest.approx(0.0241)
    hold.offer(2, None, False, "no_depth")
    assert hold.target == 2 and hold.radius() == PRIOR
    assert hold.report()["rejected"] == {"no_depth": 1}


def test_implausible_sample_is_counted_not_used():
    hold = RH.RadiusHold(PRIOR, 1, 0.004, 0.060)
    assert not hold.offer(1, 0.2)
    assert hold.estimate() is None and hold.rejected == {"implausible": 1}


def test_visibility_gate():
    ok, _ = RH.visible_enough(100, 100, 180, 182, 640, 360, 0.90)
    assert ok
    ok, why = RH.visible_enough(0, 100, 80, 180, 640, 360, 0.90)
    assert not ok and "border" in why
    # a cap 20 % of the diameter hidden: aspect 0.80, R_hat bias 10 %
    ok, why = RH.visible_enough(100, 100, 180, 164, 640, 360, 0.90)
    assert not ok and "aspect 0.800 < min_aspect 0.900" in why


def test_aspect_bias_bound_matches_the_derivation():
    """r=(w+h)/4 with one side cut by h: R_hat falls by (1-aspect)/2."""
    w = 80.0
    for aspect in (0.9, 0.95):
        r_cut = 0.25 * (w + aspect * w)
        assert 1.0 - r_cut / (0.5 * w) == pytest.approx((1.0 - aspect) / 2.0)


def test_flag_is_off_by_default_and_mapped():
    assert P.SPEC["radius_hold"][1] is False
    for name in ("radius_hold", "radius_hold_min_frames", "radius_hold_min_aspect"):
        assert P.ATTR[name] == name


# ---------------------------------------------------------------- D-85, D-86
def test_predicted_radius_is_what_a_clean_blob_would_measure():
    R, z = 0.0262, 0.19
    cam_R, cam_p = np.eye(3), np.array([0.10, -0.02, 0.15])
    fruit = cam_p + np.array([0.01, -0.02, z])
    assert RH.predicted_radius_px(FX, R, fruit, cam_R, cam_p) == pytest.approx(FX * R / z)
    # a blob with a hidden cap (aspect 0.7) measures 7.5 % small and ranges 8 % long;
    # the prediction does not
    r_clip = FX * R / z * (1.0 + 0.7) / 2.0
    assert FX * R / r_clip - z == pytest.approx(z * (1 / 0.85 - 1), rel=1e-9)
    # behind the camera: no prediction
    assert RH.predicted_radius_px(FX, R, cam_p - np.array([0, 0, 0.1]), cam_R, cam_p) is None


def test_fused_range_follows_the_tighter_sensor():
    b, sd, sr = 0.05, 0.25, 0.5
    # close in, stereo's error (~Z^2) is far below the radius range's (~Z): stereo dominates
    z, w = RH.fused_range(0.150, 0.160, FX * 0.027 / 0.150, FX, b, sd, sr)
    assert w > 0.75 and 0.150 < z < 0.1525
    # the fused value always lies between the two, and equals both when they agree
    for zs, zr in ((0.30, 0.28), (0.20, 0.23), (0.12, 0.12)):
        z, w = RH.fused_range(zs, zr, FX * 0.027 / zs, FX, b, sd, sr)
        assert min(zs, zr) - 1e-12 <= z <= max(zs, zr) + 1e-12 and 0.0 < w < 1.0
    # farther out stereo loses weight (its sigma grows with Z^2, the radius's with Z)
    w_near = RH.fused_range(0.15, 0.15, FX * 0.027 / 0.15, FX, b, sd, sr)[1]
    w_far = RH.fused_range(0.40, 0.40, FX * 0.027 / 0.40, FX, b, sd, sr)[1]
    assert w_far < w_near
