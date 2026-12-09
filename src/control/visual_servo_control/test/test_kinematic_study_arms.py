"""E1 arms of the rebuilt C1 study: the node's own H1/H2 modules, wired right."""
import numpy as np
import pytest

from visual_servo_control import kinematic_study as KS
from visual_servo_control import params as P


def test_radius_hold_arm_recovers_the_true_radius_after_min_frames():
    Km, _, _ = KS.intrinsics()
    ex = KS.radius_hold_extras()
    R_true, Zc = 0.0241, 0.20
    r = Km[0, 0] * R_true / Zc                    # exact projection, centre depth
    n = P.SPEC["radius_hold_min_frames"][1]
    used = [ex["radius"](np.array([0.0, 0.0, r]), Zc, R_true, Km) for _ in range(n)]
    assert used[0] == pytest.approx(KS.cultivar.fruit_radius_m())   # prior until held
    assert used[-1] == pytest.approx(R_true, rel=1e-9)


def test_feedforward_arm_is_zero_until_min_hits_then_tracks_a_drifting_pixel():
    ex = KS.feedforward_extras()
    Js = np.zeros((3, 5))
    min_hits = P.SPEC["feedforward_min_hits"][1]
    out = [ex["ff"](np.array([100.0 + 10.0 * 0.1 * k, 50.0, 30.0]), Js, 0.1)
           for k in range(40)]
    assert not out[0].any() and not out[min_hits - 2].any()
    assert out[-1][0] == pytest.approx(10.0, abs=0.5) and out[-1][1] == pytest.approx(0.0, abs=0.5)
    assert out[-1][2] == 0.0


def test_e1_arms_map_to_their_base_laws():
    assert set(KS.ARM_EXTRAS) == set(KS.E1_ARMS)
    assert KS.ARM_EXTRAS["closed, ibvs + R_hat"][0] == "closed, ibvs"
    assert KS.ARM_EXTRAS["closed, hybrid + feed-forward"][0] == "closed, hybrid"
