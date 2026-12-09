"""Cluster-splitting cases. Run standalone:

    python3 src/common/visual_servo_core/test/test_blob_split.py

The acceptance criterion this covers: two touching fruit must come back as TWO
detections, not be dropped - at every range the arm servos through.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from visual_servo_core import blob_geom as G          # noqa: E402
from visual_servo_core import blob_split as S         # noqa: E402

FX = 349.22918948639796
R_M = 0.020


def disc(cx, cy, r, shape):
    vv, uu = np.mgrid[0:shape[0], 0:shape[1]]
    m = (uu - cx) ** 2 + (vv - cy) ** 2 <= r * r
    vs, us = np.nonzero(m)
    return us, vs


def n_touching(k, r, gap=0.0):
    """k discs in a row, rims just meeting (gap=0) or overlapping (gap<0)."""
    span = int(2 * r * k + 40)
    shape = (int(2 * r + 40), span)
    cy = shape[0] // 2
    us, vs = [], []
    for i in range(k):
        cx = 20 + r + i * (2 * r + gap)
        u, v = disc(cx, cy, r, shape)
        us.append(u)
        vs.append(v)
    return np.concatenate(us), np.concatenate(vs), shape


def main():
    bad = 0
    if not S.HAVE_CV2:
        print("cv2 unavailable (%s) - splitting cannot be tested" % S.CV2_ERR)
        return 1

    print("two touching fruit must split into 2, at every servo range")
    for z in (0.50, 0.30, 0.22, 0.20, 0.15, 0.10):
        r_exp = G.expected_radius_px(FX, R_M, z)
        us, vs, shape = n_touching(2, r_exp)
        got = S.split_blob(us, vs, r_exp, shape)
        k = len(got) if got else 0
        ok = k == 2
        bad += 0 if ok else 1
        print("  Z=%.2f m r_exp=%5.1f px -> %s piece(s)   %s"
              % (z, r_exp, k if got else "None (DROPPED)",
                 "ok" if ok else "*** FAIL ***"))

    print("\nthree touching fruit")
    for z in (0.30, 0.20):
        r_exp = G.expected_radius_px(FX, R_M, z)
        us, vs, shape = n_touching(3, r_exp)
        got = S.split_blob(us, vs, r_exp, shape)
        k = len(got) if got else 0
        ok = k >= 2
        bad += 0 if ok else 1
        print("  Z=%.2f m r_exp=%5.1f px -> %s piece(s)   %s"
              % (z, r_exp, k, "ok" if ok else "*** FAIL ***"))

    print("\noverlapping (not merely touching) fruit")
    for z, frac in ((0.30, -0.4), (0.20, -0.4)):
        r_exp = G.expected_radius_px(FX, R_M, z)
        us, vs, shape = n_touching(2, r_exp, gap=frac * r_exp)
        got = S.split_blob(us, vs, r_exp, shape)
        k = len(got) if got else 0
        ok = k == 2
        bad += 0 if ok else 1
        print("  Z=%.2f m overlap %.0f%% -> %s piece(s)   %s"
              % (z, -frac * 100, k, "ok" if ok else "*** FAIL ***"))

    print("\na SINGLE fruit must not be split")
    for z in (0.30, 0.20, 0.10):
        r_exp = G.expected_radius_px(FX, R_M, z)
        shape = (int(2 * r_exp + 40), int(2 * r_exp + 40))
        us, vs = disc(shape[1] // 2, shape[0] // 2, r_exp, shape)
        got = S.split_blob(us, vs, r_exp, shape)
        # A single fruit never reaches split_blob in the node (classify calls
        # it ACCEPT), but if it did it must not fragment.
        ok = got is None
        bad += 0 if ok else 1
        print("  Z=%.2f m -> %s   %s"
              % (z, "None (correct)" if got is None
                 else "%d piece(s)" % len(got), "ok" if ok else "*** FAIL ***"))

    print("\ntotal recovered area must match the input")
    r_exp = G.expected_radius_px(FX, R_M, 0.25)
    us, vs, shape = n_touching(2, r_exp)
    got = S.split_blob(us, vs, r_exp, shape)
    if got:
        tot = sum(g[0] for g in got)
        ok = abs(tot - len(us)) <= 0.02 * len(us)
        bad += 0 if ok else 1
        print("  in %d px, out %d px across %d pieces   %s"
              % (len(us), tot, len(got), "ok" if ok else "*** FAIL ***"))
    else:
        bad += 1
        print("  *** FAIL *** nothing recovered")

    print("\n%s" % ("ALL PASS" if bad == 0 else "%d FAILURE(S)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
