"""D-96, Eq. (67): successive releases spread over the bucket floor."""
import numpy as np

from visual_servo_control import place_path as PP

# the base bucket as logged in PP20 it2: interior half 0.114 m; R 0.026; drop clearance 0.005
HX, HY, R, TOL = 0.114, 0.114, 0.026, 0.005


def test_first_release_is_the_centre():
    off, _ = PP.spread_drop_offset(HX, HY, R, TOL, [])
    assert np.allclose(off, 0.0)


def test_next_release_is_a_diameter_or_more_away_and_inside():
    prev = []
    for _ in range(4):
        off, _ = PP.spread_drop_offset(HX, HY, R, TOL, prev)
        assert abs(off[0]) <= HX - R - TOL + 1e-12 and abs(off[1]) <= HY - R - TOL + 1e-12
        if prev:
            assert min(np.linalg.norm(np.asarray(prev) - off, axis=1)) >= 2 * R - 1e-12
        prev.append(off)


def test_unreachable_candidates_are_skipped():
    off, _ = PP.spread_drop_offset(HX, HY, R, TOL, [[0.0, 0.0]], reachable=lambda o: o[0] <= 0.0)
    assert off[0] <= 0.0 and np.linalg.norm(off) > 0.0


def test_too_small_bucket_falls_back_to_centre():
    off, why = PP.spread_drop_offset(0.03, 0.03, R, TOL, [[0.0, 0.0]])
    assert np.allclose(off, 0.0) and "no spread" in why


def test_base_bucket_gives_nine_cells():
    _, why = PP.spread_drop_offset(HX, HY, R, TOL, [])
    assert why.startswith("spread: 9 candidates")


def test_no_reachable_candidate_reports_no_spread():
    # D-108's fallback keys on this prefix: no candidate passes the raise gate
    off, why = PP.spread_drop_offset(HX, HY, R, TOL, [[0.0, 0.0]], reachable=lambda o: False)
    assert np.allclose(off, 0.0) and why.startswith("no spread")


def test_raise_gate_keeps_four_releases_off_the_refused_corner():
    # D-108: the (-, +) corner needs a 0.06 m raise (offline, it9_spread_raise.py)
    # and is refused; four releases still find cells a diameter apart
    pitch = 2 * R
    corner = np.array([-pitch, pitch])
    prev = []
    for _ in range(4):
        off, why = PP.spread_drop_offset(HX, HY, R, TOL, prev,
                                         reachable=lambda o: not np.allclose(o, corner))
        assert why.startswith("spread") and not np.allclose(off, corner)
        if prev:
            assert min(np.linalg.norm(np.asarray(prev) - off, axis=1)) >= 2 * R - 1e-12
        prev.append(off)
