"""Blob geometry cases. Run standalone:

    python3 src/common/visual_servo_core/test/test_blob_geom.py

Kept as a plain script rather than a pytest file because /usr/bin/pytest on this
machine is Python 2 (see test_bucket_geom.py and the workspace notes), so a
pytest-only gate cannot run.

Covers the two claims the detector's gating rests on:
  1. r_exp is exactly fx*R/Z at every range the arm works through.
  2. n reads ~1 for one fruit and ~2 for two touching fruit, at ANY range -
     which is the property a fixed pixel cap does not have.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from visual_servo_core import blob_geom as G          # noqa: E402

FX = 349.22918948639796          # 640 px / 2 / tan(1.4835/2), from CameraInfo
R_M = 0.020                      # fruit_radius_m


def disc(cx, cy, r, shape=(400, 400)):
    """Digitised filled disc, returned as (us, vs) pixel indices."""
    vv, uu = np.mgrid[0:shape[0], 0:shape[1]]
    m = (uu - cx) ** 2 + (vv - cy) ** 2 <= r * r
    vs, us = np.nonzero(m)
    return us, vs


def two_touching(r, shape=(400, 400)):
    """Two discs whose rims just meet: centres exactly 2r apart."""
    u1, v1 = disc(200 - r, 200, r, shape)
    u2, v2 = disc(200 + r, 200, r, shape)
    return np.concatenate([u1, u2]), np.concatenate([v1, v2])


def check(name, got, want, tol, unit=""):
    ok = got is not None and abs(got - want) <= tol
    print("  %-46s got %8.4f%s  want %8.4f +/-%.3f  %s"
          % (name, got if got is not None else float("nan"), unit, want, tol,
             "ok" if ok else "*** FAIL ***"))
    return 0 if ok else 1


def main():
    bad = 0

    print("\n1. r_exp = fx*R/Z  (fx=%.4f, R=%.3f m)" % (FX, R_M))
    for z in (0.5, 0.3, 0.2, 0.1, 0.065):
        want = FX * R_M / z
        got = G.expected_radius_px(FX, R_M, z)
        bad += check("Z = %.3f m" % z, got, want, 1e-9, " px")

    print("\n   r_exp is undefined without a range")
    for z in (None, 0.0, -0.1):
        got = G.expected_radius_px(FX, R_M, z)
        ok = got is None
        print("  %-46s got %-8s  want None       %s"
              % ("Z = %s" % (z,), got, "ok" if ok else "*** FAIL ***"))
        bad += 0 if ok else 1

    print("\n2. n from synthetic masks")
    # Pick a range, derive the radius the fruit WOULD subtend there, draw
    # exactly that disc, and confirm n comes back to 1. Done at several ranges
    # to show the reading is scale-free - this is the property the old fixed
    # 50 px cap lacked.
    for z in (0.5, 0.3, 0.2, 0.1, 0.065):
        r_exp = G.expected_radius_px(FX, R_M, z)
        if r_exp > 190:                      # would not fit the test canvas
            print("  %-46s skipped (r_exp=%.1f px exceeds canvas)"
                  % ("Z = %.3f m" % z, r_exp))
            continue
        us, vs = disc(200, 200, r_exp)
        n = G.fruit_count(len(us), r_exp)
        bad += check("one fruit at Z = %.3f m" % z, n, 1.0, 0.02)

    for z in (0.3, 0.2, 0.1):
        r_exp = G.expected_radius_px(FX, R_M, z)
        if 2 * r_exp > 190:
            print("  %-46s skipped (2*r_exp=%.1f px exceeds canvas)"
                  % ("Z = %.3f m" % z, 2 * r_exp))
            continue
        us, vs = two_touching(r_exp)
        n = G.fruit_count(len(us), r_exp)
        bad += check("two touching at Z = %.3f m" % z, n, 2.0, 0.04)

    print("\n3. shape separates one fruit from two touching ones")
    r_exp = G.expected_radius_px(FX, R_M, 0.30)      # 23.3 px
    for label, (us, vs), want_sol, want_circ in (
            ("single disc", disc(200, 200, r_exp), 1.0, 1.0),
            ("two touching", two_touching(r_exp), 0.85, 0.80)):
        area = len(us)
        sol = G.solidity(area, G.convex_hull_area(us, vs))
        per = G.mask_perimeter(us, vs, (400, 400))
        circ = G.circularity(area, per)
        print("  %-20s solidity %.3f  circularity %.3f" % (label, sol, circ))
        if label == "single disc":
            bad += 0 if (sol > 0.90 and circ > 0.85) else 1
            if not (sol > 0.90 and circ > 0.85):
                print("    *** FAIL *** a single fruit must pass both gates")
        else:
            bad += 0 if (sol < 0.90 or circ < 0.85) else 1
            if not (sol < 0.90 or circ < 0.85):
                print("    *** FAIL *** two touching fruit must fail a gate")

    print("\n4. depth sampling must find the fruit, not the background")
    rng = np.random.RandomState(7)
    SPREAD = 0.04                     # one fruit's own depth extent
    depth_cases = [
        # name, samples, want
        ("clean fruit at 0.24",
         rng.normal(0.24, 0.005, 60), 0.24),
        ("30% background at 1.4",
         np.concatenate([rng.normal(0.24, 0.005, 42),
                         rng.normal(1.40, 0.02, 18)]), 0.24),
        # The case that broke the rig: background is the MAJORITY, so the
        # median is background and only a near-side estimator survives.
        ("70% background at 1.4",
         np.concatenate([rng.normal(0.24, 0.005, 18),
                         rng.normal(1.40, 0.02, 42)]), 0.24),
        ("85% background at 0.62",
         np.concatenate([rng.normal(0.24, 0.005, 9),
                         rng.normal(0.62, 0.02, 51)]), 0.24),
    ]
    for name, samples, want in depth_cases:
        got = G.nearest_surface_depth(samples, SPREAD)
        med = float(np.median(samples))
        ok = got is not None and abs(got - want) <= 0.015
        bad += 0 if ok else 1
        print("  %-26s nearest %-7s plain-median %-7s want %.2f  %s"
              % (name, "%.3f" % got if got else "None", "%.3f" % med, want,
                 "ok" if ok else "*** FAIL ***"))

    print("   a few speckles in front must NOT become the surface")
    samples = np.concatenate([np.array([0.05, 0.06, 0.07]),
                              rng.normal(0.24, 0.005, 60)])
    got = G.nearest_surface_depth(samples, SPREAD)
    ok = got is not None and abs(got - 0.24) <= 0.015
    bad += 0 if ok else 1
    print("  %-26s got %s  %s"
          % ("3 speckles at 0.05-0.07", "%.3f" % got if got else "None",
             "ok" if ok else "*** FAIL ***"))

    print("\n5. the decision rule")
    cases = [
        ("one fruit",        1.00, 0.99, 0.98, G.ACCEPT),
        ("noise sliver",     0.20, 0.99, 0.98, G.REJECT_SMALL),
        ("two touching",     2.05, 0.86, 0.78, G.CLUSTER),
        ("big but convex",   2.05, 0.99, 0.98, G.ACCEPT),
        ("ragged but small", 1.00, 0.50, 0.50, G.ACCEPT),
        ("no depth, ragged", None, 0.50, 0.50, G.CLUSTER),
        ("no depth, round",  None, 0.99, 0.98, G.ACCEPT),
    ]
    for name, n, sol, circ, want in cases:
        got = G.classify(n, sol, circ, 0.4, 1.5, 0.90, 0.85)
        ok = got == want
        print("  %-20s n=%-6s sol=%.2f circ=%.2f -> %-13s %s"
              % (name, "%.2f" % n if n is not None else "None", sol, circ,
                 got, "ok" if ok else "*** FAIL (want %s)" % want))
        bad += 0 if ok else 1

    print("\n%s" % ("ALL PASS" if bad == 0 else "%d FAILURE(S)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
