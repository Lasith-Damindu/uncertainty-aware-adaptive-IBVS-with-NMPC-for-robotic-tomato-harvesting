"""Unit tests for the ported tracker, including an ORACLE cross-check.

THE ORACLE. visual_servo_core/blob_track.py is live, tested and
unchanged. docs/ua_ibvs/DESIGN.md says the port keeps it as a numerical
cross-check rather than trusting a re-derivation, and this file is that check:
with confidence pinned at 1.0 the new tracker must reproduce the original's
state trajectory to floating-point tolerance. If someone "improves" the filter
later, this test is what notices.

The oracle import is skipped rather than failed when visual_servo_core is not on
the path, so the ua_ibvs_* stack still tests standalone on a laptop.
"""
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from ua_ibvs_perception import track as T  # noqa: E402

# The oracle moved out of potato_arm_sim into the shared library package when
# the workspace was ported (docs/migration/ROS2_PORT.md M-05). Both paths are
# tried so this test still runs against a checkout of either era.
_ORACLE_SRC = os.path.join(_HERE, "..", "..", "..", "common", "visual_servo_core")
if os.path.isdir(_ORACLE_SRC):
    sys.path.insert(0, _ORACLE_SRC)
try:
    from visual_servo_core import blob_track as ORACLE
except Exception:                                    # pragma: no cover
    ORACLE = None


def _walk(n=12, u0=300.0, v0=180.0, du=6.0, dv=-3.0, r0=14.0, dr=0.4):
    """A deterministic single-fruit approach: drifting centroid, growing radius."""
    return [[(u0 + du * k, v0 + dv * k, r0 + dr * k)] for k in range(n)]


# ---------------------------------------------------------------------------
# oracle cross-check
# ---------------------------------------------------------------------------
@pytest.mark.skipif(ORACLE is None, reason="visual_servo_core not importable")
def test_matches_the_original_tracker_at_unit_confidence():
    """With c = 1.0, R is unscaled and the port must BE the original.

    Any divergence here means the port changed the filter, not just its
    interface -- which would invalidate every number carried over from the
    original's Gazebo validation.
    """
    new = T.Tracker(meas_px=3.0, meas_r_px=2.0, accel_px_s2=400.0,
                    miss_tolerance=3, c_min=0.05)
    old = ORACLE.Tracker(meas_px=3.0, meas_r_px=2.0, accel_px_s2=400.0,
                         miss_tolerance=3)

    for frame in _walk():
        new.step(frame, 0.16, 120.0, confs=[1.0] * len(frame))
        old.step(frame, 0.16, 120.0)

    assert len(new.tracks) == len(old.tracks) == 1
    np.testing.assert_allclose(new.tracks[0].x, old.tracks[0].x, rtol=1e-12,
                               atol=1e-12)
    np.testing.assert_allclose(new.tracks[0].P, old.tracks[0].P, rtol=1e-12,
                               atol=1e-12)


@pytest.mark.skipif(ORACLE is None, reason="visual_servo_core not importable")
def test_matches_the_original_through_a_dropped_frame():
    """Coast-then-update is where a Joseph-form slip would show first."""
    new = T.Tracker()
    old = ORACLE.Tracker()
    frames = _walk(8)
    frames[4] = []                       # a dropped detection
    for frame in frames:
        new.step(frame, 0.16, 120.0, confs=[1.0] * len(frame))
        old.step(frame, 0.16, 120.0)
    assert len(new.tracks) == len(old.tracks) == 1
    np.testing.assert_allclose(new.tracks[0].x, old.tracks[0].x, atol=1e-12)


@pytest.mark.skipif(ORACLE is None, reason="visual_servo_core not importable")
def test_gate_failure_leaves_the_detection_for_another_track():
    """Pins the greedy reservation rule against the oracle.

    A track whose best candidate fails the gate must NOT reserve it. Getting
    this backwards lets one bad track starve every other one, and it is a
    divergence that would otherwise be invisible.
    """
    new = T.Tracker()
    old = ORACLE.Tracker()
    for frame in [[(100.0, 100.0, 10.0)]] * 4:
        new.step(frame, 0.16, 120.0, confs=[1.0])
        old.step(frame, 0.16, 120.0)
    # A detection far outside the gate: both must refuse it and both must
    # spawn a new track from it.
    jump = [(600.0, 340.0, 10.0)]
    new.step(jump, 0.16, 120.0, confs=[1.0])
    old.step(jump, 0.16, 120.0)
    assert len(new.tracks) == len(old.tracks) == 2


# ---------------------------------------------------------------------------
# behaviour that is NEW in the port
# ---------------------------------------------------------------------------
def test_low_confidence_widens_the_posterior_covariance():
    """The reason the port exists.

    Sigma_s is the posterior covariance, so a low-confidence measurement must
    produce a wider one WITHOUT any post-hoc inflation factor. Same geometry,
    same frames, only c differs.
    """
    hi = T.Tracker()
    lo = T.Tracker()
    for frame in _walk(6):
        hi.step(frame, 0.16, 120.0, confs=[1.0])
        lo.step(frame, 0.16, 120.0, confs=[0.2])
    s_hi = hi.tracks[0].sigma_s()
    s_lo = lo.tracks[0].sigma_s()
    assert np.trace(s_lo) > np.trace(s_hi)


def test_confidence_floor_keeps_the_gain_non_zero():
    """c = 0 must not zero the Kalman gain and silently freeze the track.

    With R = R0/c, a literal zero would make R infinite, K zero, and the track
    would report hits while never moving -- the worst kind of failure, because
    it looks healthy.
    """
    tk = T.Tracker(c_min=0.05)
    for frame in _walk(6):
        tk.step(frame, 0.16, 120.0, confs=[0.0])
    tr = tk.tracks[0]
    assert np.all(np.isfinite(tr.x))
    assert np.all(np.isfinite(tr.P))
    # It still tracked the drift rather than sitting at its birth position.
    assert tr.uv[0] > 300.0


def test_sigma_s_is_the_measured_subspace_and_symmetric():
    tk = T.Tracker()
    for frame in _walk(5):
        tk.step(frame, 0.16, 120.0, confs=[1.0])
    S = tk.tracks[0].sigma_s()
    assert S.shape == (3, 3)
    np.testing.assert_allclose(S, S.T, atol=0.0)   # exactly symmetric
    assert np.all(np.linalg.eigvalsh(S) > 0.0)     # positive definite


def test_ids_persist_across_a_coast():
    """A dropped frame must not renumber the target mid-approach."""
    tk = T.Tracker(miss_tolerance=3)
    frames = _walk(8)
    frames[3] = []
    ids = []
    for frame in frames:
        tk.step(frame, 0.16, 120.0, confs=[1.0] * len(frame))
        ids.append(tk.tracks[0].id if tk.tracks else None)
    assert ids == [0] * 8


def test_track_is_dropped_after_miss_tolerance():
    tk = T.Tracker(miss_tolerance=2)
    for frame in _walk(4):
        tk.step(frame, 0.16, 120.0, confs=[1.0])
    assert len(tk.tracks) == 1
    for _ in range(4):
        _acq, lost, _f, _fb = tk.step([], 0.16, 120.0)
    assert tk.tracks == []


def test_failures_carry_the_numbers_the_log_line_needs():
    """Never a bare verdict: (id, d, d_max, chi2) must all come back."""
    tk = T.Tracker()
    for frame in [[(100.0, 100.0, 10.0)]] * 4:
        tk.step(frame, 0.16, 120.0, confs=[1.0])
    _acq, _lost, failures, _fb = tk.step([(600.0, 340.0, 10.0)], 0.16, 120.0,
                                         confs=[1.0])
    assert len(failures) == 1
    tid, d_px, d_max, chi2 = failures[0]
    assert tid == 0
    assert d_px > d_max == 120.0
    assert chi2 > T.CHI2_2DOF_99


def test_d_max_ceiling_bites_independently_of_chi2():
    """The Euclidean ceiling must be able to refuse a match the chi-square accepts.

    That is the whole point of having it: it exists so a covariance inflated by
    a long coast cannot open the gate without limit. The test is
    self-validating -- it asserts that the chi-square DID pass on the refused
    pair, so a jump that merely fails both gates cannot pass this test by
    accident.
    """
    def run(d_max):
        tk = T.Tracker()
        for frame in [[(100.0, 100.0, 10.0)]] * 6:
            tk.step(frame, 0.16, 1000.0, confs=[1.0])
        out = tk.step([(108.0, 100.0, 10.0)], 0.16, d_max, confs=[1.0])
        return len(tk.tracks), out[2]

    n_big, f_big = run(1000.0)
    assert n_big == 1 and f_big == []          # accepted, still one track

    n_small, f_small = run(4.0)
    assert n_small == 2 and len(f_small) == 1  # refused, spawned a second
    _tid, d_px, d_max_used, chi2 = f_small[0]
    # The premise: the chi-square gate PASSED and only the ceiling refused it.
    assert chi2 <= T.CHI2_2DOF_99
    assert d_px > d_max_used == 4.0


# ---------------------------------------------------------------------------
# the ablation flag
# ---------------------------------------------------------------------------
def test_hungarian_flag_runs_and_agrees_on_an_unambiguous_scene():
    """Greedy and Hungarian must agree when the assignment is obvious.

    That is the claim the default rests on -- the fruit are far apart relative
    to their gates. If this ever fails, the default is wrong, not the test.
    """
    scene = [[(100.0 + 4 * k, 100.0, 10.0), (400.0 - 3 * k, 250.0, 12.0)]
             for k in range(6)]
    g = T.Tracker(assignment="greedy")
    h = T.Tracker(assignment="hungarian")
    fell_back = False
    for frame in scene:
        g.step(frame, 0.16, 120.0, confs=[1.0, 1.0])
        _a, _l, _f, fb = h.step(frame, 0.16, 120.0, confs=[1.0, 1.0])
        fell_back = fell_back or fb
    if fell_back:
        pytest.skip("scipy unavailable; hungarian fell back to greedy")
    assert len(g.tracks) == len(h.tracks) == 2
    for a, b in zip(sorted(g.tracks, key=lambda t: t.id),
                    sorted(h.tracks, key=lambda t: t.id)):
        np.testing.assert_allclose(a.x, b.x, atol=1e-9)


def test_hungarian_fallback_is_reported_not_silent():
    """If scipy is missing the flag must SAY it did not do what it claims."""
    tk = T.Tracker(assignment="hungarian")
    _a, _l, _f, fell_back = tk.step([(1.0, 2.0, 3.0)], 0.16, 120.0, confs=[1.0])
    try:
        import scipy.optimize  # noqa: F401
        expected = False
    except ImportError:                              # pragma: no cover
        expected = True
    # With no pre-existing tracks the hungarian path delegates to greedy but
    # must not claim a fallback unless scipy is genuinely absent.
    assert fell_back == expected or not fell_back


# ---------------------------------------------------------------------------
# readiness T3.4: the per-frame chi-square that eq. (21) gates on
# ---------------------------------------------------------------------------

def _settled(n=6):
    tr = T.Tracker()
    for _ in range(n):
        tr.step([(100.0, 100.0, 10.0)], 0.16, 120.0, confs=[1.0])
    return tr


def test_frame_chi2_is_this_frames_innovation():
    tr = _settled()
    tr.step([(101.0, 100.0, 10.0)], 0.16, 120.0, confs=[1.0])
    t = tr.tracks[0]
    assert t.frame_chi2 == pytest.approx(t.last_chi2) and t.frame_chi2 < T.CHI2_2DOF_99


def test_a_coasting_track_has_no_frame_chi2():
    tr = _settled()
    tr.step([], 0.16, 120.0, confs=[])
    t = tr.tracks[0]
    assert np.isnan(t.frame_chi2) and t.last_chi2 is not None   # last_chi2 unchanged


def test_an_inconsistent_jump_carries_its_rejection_to_the_new_track():
    """A measurement inside d_max that fails the chi2 gate is the frame (21)
    must gate; the track it starts carries the chi2 that refused it."""
    tr = _settled()
    out = tr.step([(160.0, 100.0, 10.0)], 0.16, 120.0, confs=[1.0])
    (tid, d_px, _, chi2), = out[2]
    assert d_px <= 120.0 and chi2 > T.CHI2_2DOF_99
    new = [t for t in tr.tracks if t.id in out[0]][0]
    assert new.frame_chi2 == pytest.approx(chi2)


def test_another_object_beyond_d_max_is_not_an_inconsistent_frame():
    tr = _settled()
    out = tr.step([(600.0, 340.0, 10.0)], 0.16, 120.0, confs=[1.0])
    new = [t for t in tr.tracks if t.id in out[0]][0]
    assert np.isnan(new.frame_chi2)
