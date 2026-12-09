#!/usr/bin/env python3
"""Tests for blob_gate. No ROS, no Gazebo -- runs in well under a second.

    python3 src/common/visual_servo_core/test/test_blob_gate.py

The headline test is test_replays_the_reported_flap: it feeds the EXACT
sequence from the bug report through the gate and asserts the verdict stops
flipping.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visual_servo_core import blob_gate as BG          # noqa: E402

FX = 349.23
R_PRIOR = 0.020


def blob(u, v, r, z, sol=0.95, circ=0.90):
    return {"u": u, "v": v, "r_meas": r, "z": z, "solidity": sol, "circ": circ}


def run(bank, rows, fx=FX, r_prior=R_PRIOR):
    """Feed one blob per frame; return the accepted-state history."""
    hist = []
    for r, z in rows:
        bank.step([blob(300.0, 180.0, r, z)], fx, r_prior)
        t = bank.tracks[0]
        hist.append(t.accepted)
    return hist


# ---------------------------------------------------------------- the bug
# The six rows quoted in the report, plus the two the report attributes to
# blob id=2. r_meas swings 14.6 .. 19.7 px at Z 0.228 .. 0.255.
REPORTED = [(19.7, 0.228), (14.6, 0.255), (19.6, 0.240),
            (12.7, 0.240), (20.0, 0.240), (19.7, 0.232),
            (15.1, 0.248), (19.4, 0.236)]


def test_legacy_gate_really_does_flap():
    """Guard the premise: with the old settings the verdict must be unstable.

    If this ever fails, the fix below is being validated against a bug that no
    longer reproduces, and the test suite is lying to us.
    """
    bank = BG.GateBank()
    bank.configure(mode=BG.GATE_N, n_hi=0.40, n_lo=0.40,
                   ema_alpha_r=1.0, ema_alpha_z=1.0, use_median=False,
                   vote_window=1, vote_needed=1, vote_drop=1,
                   confirm_hits=1, shape_veto=False)
    hist = run(bank, REPORTED)
    flips = sum(1 for a, b in zip(hist, hist[1:]) if a != b)
    assert flips >= 3, "expected the legacy gate to flap, saw %d flips (%s)" % (
        flips, hist)
    print("  legacy gate flaps %d times over %d frames: %s"
          % (flips, len(hist), ["A" if h else "R" for h in hist]))


def test_replays_the_reported_flap():
    """Same data, new gate: acquire once, then hold. Zero drops."""
    bank = BG.GateBank()
    bank.configure(mode=BG.GATE_RADIUS, r_obs_min_m=0.008, r_obs_max_m=0.032,
                   r_obs_hyst_m=0.003, ema_alpha_r=0.45, ema_alpha_z=0.35,
                   use_median=True, vote_window=5, vote_needed=3, vote_drop=2,
                   confirm_hits=2, shape_veto=False)
    hist = run(bank, REPORTED)
    # Once accepted it must never drop again.
    assert True in hist, "never acquired: %s" % (hist,)
    first = hist.index(True)
    assert all(hist[first:]), "dropped after acquiring: %s" % (hist,)
    flips = sum(1 for a, b in zip(hist, hist[1:]) if a != b)
    assert flips == 1, "expected exactly one transition, got %d (%s)" % (
        flips, hist)
    t = bank.tracks[0]
    print("  stabilised: acquired at frame %d, R_obs=%.2f mm, smoothed "
          "r=%.1f px" % (first, 1000 * t.r_obs, t.r))


def test_small_fruit_that_the_scalar_prior_rejects_is_accepted():
    """The three plantation fruit at R = 10.8 / 11.3 / 11.75 mm.

    Under GATE_N with R_belief = 20 mm their best attainable n is 0.29 .. 0.35,
    below the 0.40 gate -- rejected no matter how clean the mask is. Under
    GATE_RADIUS they are simply small fruit, and pass.
    """
    for r_true in (0.01080, 0.01130, 0.01175):
        z = 0.240
        r_px = FX * r_true / z                     # a perfect measurement
        rows = [(r_px, z)] * 8

        legacy = BG.GateBank()
        legacy.configure(mode=BG.GATE_N, n_hi=0.40, n_lo=0.28,
                         vote_window=5, vote_needed=3, vote_drop=2,
                         confirm_hits=2, shape_veto=False)
        assert not any(run(legacy, rows)), (
            "legacy gate unexpectedly accepted R=%.4f" % r_true)

        fixed = BG.GateBank()
        fixed.configure(mode=BG.GATE_RADIUS, r_obs_min_m=0.008,
                        r_obs_max_m=0.032, r_obs_hyst_m=0.003,
                        vote_window=5, vote_needed=3, vote_drop=2,
                        confirm_hits=2, shape_veto=False)
        h = run(fixed, rows)
        assert h[-1], "radius gate rejected a real %.1f mm fruit" % (
            1000 * r_true)
        n_best = (r_true / R_PRIOR) ** 2
        print("  R=%.2f mm: legacy n_best=%.3f REJECTED, radius gate ACCEPTS"
              % (1000 * r_true, n_best))


def test_satellite_fragment_is_still_rejected():
    """A 4 mm back-solved speck must not get in just because we widened."""
    z = 0.253
    r_px = FX * 0.004 / z
    bank = BG.GateBank()
    bank.configure(mode=BG.GATE_RADIUS, r_obs_min_m=0.008, r_obs_max_m=0.032,
                   vote_window=5, vote_needed=3, vote_drop=2, confirm_hits=2)
    assert not any(run(bank, [(r_px, z)] * 10)), "satellite was accepted"
    print("  4.0 mm satellite stays rejected over 10 frames")


def test_survives_occlusion_without_dropping():
    """Confirmed target, then 4 frames of total loss, then it returns.

    max_misses=6, so the track must coast and keep its ID and its state.
    """
    bank = BG.GateBank()
    bank.configure(mode=BG.GATE_RADIUS, r_obs_min_m=0.008, r_obs_max_m=0.032,
                   vote_window=5, vote_needed=3, vote_drop=2, confirm_hits=2,
                   max_misses=6)
    good = blob(300.0, 180.0, FX * 0.019 / 0.24, 0.24)
    for _ in range(6):
        bank.step([good], FX, R_PRIOR)
    tid = bank.tracks[0].id
    assert bank.tracks[0].accepted
    for k in range(4):
        bank.step([], FX, R_PRIOR)                 # nothing visible at all
        assert bank.tracks, "track deleted after %d blank frames" % (k + 1)
        assert bank.tracks[0].accepted, (
            "track lost ACCEPT after %d blank frames -- a miss must not vote "
            "against" % (k + 1))
    assert bank.tracks[0].id == tid, "track ID changed across occlusion"
    # ...and it must still be ACCEPT when the fruit reappears.
    bank.step([good], FX, R_PRIOR)
    assert bank.tracks[0].accepted and bank.tracks[0].id == tid
    print("  held track T%d ACCEPT through 4 blank frames and recovery"
          % (tid,))


def test_track_is_eventually_retired():
    bank = BG.GateBank()
    bank.configure(max_misses=3, vote_window=5, vote_needed=3, confirm_hits=1)
    bank.step([blob(300.0, 180.0, 28.0, 0.24)], FX, R_PRIOR)
    for _ in range(6):
        bank.step([], FX, R_PRIOR)
    assert not bank.tracks, "track outlived max_misses"
    print("  track retired after exceeding max_misses")


def test_ids_are_stable_with_two_fruit():
    """Two fruit that swap apparent size must not swap IDs."""
    bank = BG.GateBank()
    bank.configure(mode=BG.GATE_RADIUS, confirm_hits=1, assoc_radius_px=45.0)
    ids = []
    for k in range(10):
        a = blob(200.0 + k, 180.0, 30.0 - k, 0.24)     # shrinking
        b = blob(400.0 - k, 180.0, 20.0 + k, 0.24)     # growing
        bank.step([a, b], FX, R_PRIOR)
        ids.append(tuple(sorted(t.id for t in bank.tracks)))
    assert len(set(ids)) == 1, "IDs churned: %s" % (set(ids),)
    assert len(bank.tracks) == 2
    print("  two fruit kept stable IDs %s across a size crossover" % (ids[-1],))


def test_smoothing_shrinks_the_n_spread():
    """The quantitative claim: smoothing r before squaring is worth double."""
    raw_r = [r for r, _ in REPORTED]
    z = 0.240
    r_exp = FX * R_PRIOR / z
    raw_n = [(r / r_exp) ** 2 for r in raw_r]

    bank = BG.GateBank()
    bank.configure(mode=BG.GATE_N, ema_alpha_r=0.45, ema_alpha_z=0.35,
                   use_median=True, confirm_hits=1)
    sm_n = []
    for r in raw_r:
        bank.step([blob(300.0, 180.0, r, z)], FX, R_PRIOR)
        if bank.tracks[0].n is not None:
            sm_n.append(bank.tracks[0].n)
    spread_raw = max(raw_n) - min(raw_n)
    spread_sm = max(sm_n) - min(sm_n)
    assert spread_sm < 0.5 * spread_raw, (
        "smoothing did not halve the n spread: raw %.3f smoothed %.3f"
        % (spread_raw, spread_sm))
    print("  n spread: raw %.3f -> smoothed %.3f (%.0f%% reduction)"
          % (spread_raw, spread_sm,
             100.0 * (1.0 - spread_sm / spread_raw)))


def test_configure_rejects_typos():
    bank = BG.GateBank()
    try:
        bank.configure(n_hi=0.5, nonexistent_param=1)
    except KeyError:
        print("  configure() rejects unknown parameter names")
        return
    raise AssertionError("configure() silently accepted an unknown parameter")


# ------------------------------------------------- identity through arm motion
# v6 step 1 (user decision 2026-10-28): an eye-in-hand camera moves, the fruit
# jumps past assoc_radius_px or leaves the view, and must keep its ID.
import math as _m                                       # noqa: E402

import numpy as _np                                     # noqa: E402

K = (FX, FX, 320.0, 200.0)
SIZE = (640, 400)
R_LOOK_X = _np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical z = base +x
FRUIT = {"A": ((0.30, 0.000, 0.10), 0.025, 5.0), "B": ((0.30, 0.045, 0.10), 0.020, 8.0)}


def cam_at(y=0.0, yaw=0.0):
    """Camera 0.2 m in front of the fruit, slid by y and turned by yaw."""
    c, s_ = _m.cos(yaw), _m.sin(yaw)
    T = _np.eye(4)
    T[:3, :3] = _np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R_LOOK_X
    T[:3, 3] = (0.10, y, 0.10)
    return {"T": T, "K": K, "size": SIZE}


def view(cam, hide=()):
    """The blobs this camera sees: projection, apparent radius, centre depth."""
    out, T = [], cam["T"]
    for name, (p, r, hue) in sorted(FRUIT.items()):
        if name in hide:
            continue
        q = T[:3, :3].T @ (_np.array(p) - T[:3, 3])
        if q[2] <= 0.0:
            continue
        u, v = FX * q[0] / q[2] + K[2], FX * q[1] / q[2] + K[3]
        if 0.0 <= u < SIZE[0] and 0.0 <= v < SIZE[1]:
            b = blob(u, v, FX * r / q[2], float(q[2]))
            b["hue"] = hue
            out.append((name, b))
    return out


def scripted_arm_move():
    """Still (6), slide 3 x 30 mm (fruit jump ~52 px/frame), turn away (2),
    hold out of view (8, longer than max_misses), turn back (2), still (4)."""
    poses = [cam_at() for _ in range(6)]
    poses += [cam_at(y=0.03 * k) for k in (1, 2, 3)]
    poses += [cam_at(y=0.09, yaw=a) for a in (0.6, 1.2)]
    poses += [cam_at(y=0.09, yaw=1.2) for _ in range(8)]
    poses += [cam_at(y=0.09, yaw=a) for a in (0.6, 0.0)]
    poses += [cam_at(y=0.09) for _ in range(4)]
    return poses


def follow(bank, poses, hide_at=lambda k: ()):
    """IDs of the tracks carrying A and B, each frame they are seen."""
    seen = {"A": [], "B": []}
    for k, cam in enumerate(poses):
        vis = view(cam, hide_at(k))
        bank.step([b for _, b in vis], FX, R_PRIOR, cam=cam, stamp=0.4 * k)
        for i, (name, _b) in enumerate(vis):
            t = next((t for t in bank.tracks if t.blob_idx == i), None)
            if t is not None:
                seen[name].append(t.id)
    return seen


def test_fruit_keeps_its_id_through_a_scripted_arm_move():
    bank = BG.GateBank()
    bank.configure(confirm_hits=2)
    seen = follow(bank, scripted_arm_move())
    assert len(set(seen["A"])) == 1 and len(set(seen["B"])) == 1, seen
    assert seen["A"][0] != seen["B"][0]
    assert len(seen["A"]) >= 14, "A was not seen again after the move: %s" % seen["A"]
    print("  A kept id %d over %d sightings, B kept id %d, through a 90 mm slide and "
          "8 frames out of view" % (seen["A"][0], len(seen["A"]), seen["B"][0]))


def test_premise_pixel_only_tracker_loses_the_id_on_the_same_move():
    """If this fails the test above is not testing the bug any more."""
    bank = BG.GateBank()
    bank.configure(confirm_hits=2, ego_motion=False)
    seen = follow(bank, scripted_arm_move())
    assert len(set(seen["A"])) > 1, "pixel-only kept A's id: %s" % seen["A"]
    print("  pixel-only association: A's ids %s" % sorted(set(seen["A"])))


def test_a_retired_fruit_that_reappears_gets_its_old_id():
    """Still camera, A hidden 10 frames (> max_misses 6, so retired), back."""
    bank = BG.GateBank()
    bank.configure(confirm_hits=2, max_misses=6)
    seen = follow(bank, [cam_at()] * 20, hide_at=lambda k: ("A",) if 5 <= k < 15 else ())
    assert len(set(seen["A"])) == 1, seen["A"]
    print("  A retired after 7 unseen frames and came back as id %d" % seen["A"][0])


def test_a_different_fruit_in_the_same_place_does_not_inherit_the_id():
    bank = BG.GateBank()
    bank.configure(confirm_hits=2, max_misses=6)
    cam = cam_at()
    for _ in range(5):
        bank.step([b for _, b in view(cam)], FX, R_PRIOR, cam=cam, stamp=0.0)
    a_id = next(t.id for t in bank.tracks if t.blob_idx == 0)
    for _ in range(8):
        bank.step([b for n, b in view(cam) if n != "A"], FX, R_PRIOR, cam=cam, stamp=1.0)
    big = dict(view(cam))["A"]
    big["r_meas"] *= 1.6                                   # 40 mm, not 25 mm
    bank.step([big] + [b for n, b in view(cam) if n != "A"], FX, R_PRIOR, cam=cam, stamp=2.0)
    new = next(t for t in bank.tracks if t.blob_idx == 0)
    assert new.id != a_id, "a 1.6x larger fruit took the retired fruit's id"
    print("  a 1.6x larger fruit at A's spot got a new id (%d, not %d)" % (new.id, a_id))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        print("%s:" % fn.__name__)
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print("  FAIL: %s" % exc)
    print("\n%d/%d passed" % (len(fns) - failed, len(fns)))
    sys.exit(1 if failed else 0)
