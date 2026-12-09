"""Containment classifier cases. Run standalone:

    python3 src/common/visual_servo_core/test/test_bucket_geom.py

Kept as a plain script rather than a pytest file because /usr/bin/pytest on this
machine is Python 2 (see the workspace notes), so a pytest-only gate cannot run.
"""
import os, sys, yaml
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PKG, "src"))
from visual_servo_core.bucket_geom import BucketGeometry


def cases(g, bx, by, r=0.020):
    return [
        ("on the inner floor, centre",     (bx,       by,      g.floor_top + r),    True,  "CONTAINED"),
        ("on the floor, near the wall",    (bx+0.075, by,      g.floor_top + r),    True,  "CONTAINED"),
        ("mid-cavity (in flight)",         (bx,       by,      g.floor_top+0.05),   True,  "CONTAINED"),
        ("balanced ON THE RIM",            (bx+0.114, by,      g.rim_z),            False, "OUTSIDE_BUCKET"),
        ("just above the rim, centred",    (bx,       by,      g.rim_z+0.02),       False, "ABOVE_RIM"),
        ("bounced out, on the ground",     (bx+0.30,  by,      0.02),               False, "OUTSIDE_BUCKET"),
        ("resting on OUTSIDE of wall",     (bx+0.16,  by,      g.floor_top+0.05),   False, "OUTSIDE_WALL"),
        ("sitting on the stand below",     (bx,       by,      g.stand_h*0.5),      False, "BELOW_FLOOR"),
        ("fell THROUGH the floor",         (bx,       by,      g.floor_top-0.05),   False, "BELOW_FLOOR"),
        ("squeezed between segments",      (bx+0.112, by+0.02, g.floor_top+0.05),   False, "OUTSIDE_WALL"),
    ]


def main():
    cfg = yaml.safe_load(open(os.path.join(PKG, "config", "bucket.yaml")))
    bx, by, _ = cfg["bucket"]["pose_base"]
    g = BucketGeometry(cfg, origin_world=(bx, by, 0.0))
    print("floor_top %.4f  rim %.4f  inner_r %.4f..%.4f\n"
          % (g.floor_top, g.rim_z, g.inner_r_base, g.inner_r_rim))
    print("%-32s %-9s %-9s %s" % ("case", "expect", "got", "reason"))
    bad = 0
    for name, p, exp, exp_reason in cases(g, bx, by):
        ok, reason, _ = g.classify(p, 0.020)
        good = (ok == exp) and reason.startswith(exp_reason)
        bad += 0 if good else 1
        print("%-32s %-9s %-9s %-46s %s"
              % (name, exp, ok, reason, "ok" if good else "*** FAIL ***"))
    print("\n%d/%d cases correct" % (len(cases(g, bx, by)) - bad, len(cases(g, bx, by))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
