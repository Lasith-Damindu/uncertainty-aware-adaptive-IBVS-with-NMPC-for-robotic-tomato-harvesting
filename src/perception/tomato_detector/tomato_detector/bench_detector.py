"""Per-stage latency of the detector's per-pixel work.

    ros2 run tomato_detector bench_detector
    ros2 run tomato_detector bench_detector --reps 100

WHY THIS FILE EXISTS AGAIN. `tomato_detector_node.label_blobs` and
`hsv_from_rgb` both cite "(bench_detector.py, nvpmodel 0)" for their numbers
and the file was not in the tree — so the one claim in the detector that is
stated as measured could not be re-measured, which is the same defect class as
a transcribed constant: correct when written, plausible forever after, and
nothing fails when it goes stale. It had in fact gone stale. Those two stages
are ~1 ms each and were never the detector's cost; the per-blob GEOMETRY stage
was 59.9 ms of a 67.7 ms budget (D-60).

WHAT IT MEASURES, AND WHAT IT DELIBERATELY DOES NOT. Only the per-frame,
per-pixel path: colour conversion, the hue/sat/val band mask, morphology,
connected components, per-blob geometry and depth sampling. It does NOT measure
the simulator, which on this rig is the actual throughput limit by two orders
of magnitude — `crop:=density` MEASURED RTF 0.0030 against `crop:=harvest`'s
0.0265 (D-61). A detector stage is worth optimising here only for headroom; do
not read a number from this tool as a frame rate.

THE FRAME IS SYNTHETIC, AND ITS GEOMETRY IS READ, NOT TYPED. Resolution comes
from `gemini305.yaml` through `ua_ibvs_sim.gemini305`, so this measures the
camera the rig actually has. The discs are fruit-coloured and fruit-sized so
the blob stages get representative work; a blank frame would report the cost of
finding nothing.

TIMING PRECONDITION, WHICH THIS MACHINE CANNOT SATISFY. the development notes requires
`nvpmodel -m 0` and `jetson_clocks --fan` before any timing run. **Both
binaries are absent from this container** — it is not a sudo problem — and the
governor stays at `schedutil`. Every number this tool prints therefore carries
that caveat, and it prints the caveat itself rather than leaving the reader to
remember it. Medians over `--reps` are used rather than means, because the
governor produces occasional long samples that a mean would carry.
"""
import argparse
import statistics as S
import sys
import time

import numpy as np

try:
    import cv2
    HAVE_CV2 = True
except Exception:                                          # noqa: BLE001
    HAVE_CV2 = False

from visual_servo_core import blob_geom as G
from tomato_detector.tomato_detector_node import hsv_from_rgb, label_blobs

#: Fruit-sized discs, as (u, v, radius_px). Spread across the frame and
#: spanning the radii the gate actually sees: the hull cost scales with blob
#: size, so one size would measure one point of a curve.
DISCS = ((180, 150, 34), (330, 220, 27), (480, 130, 19),
         (250, 320, 23), (545, 300, 15))


def _geometry():
    """(width, height) from gemini305.yaml, never a literal."""
    from ua_ibvs_sim import gemini305 as G305
    geo = G305.sim_geometry(G305.load())
    return int(geo["width"]), int(geo["height"])


def make_frame(w, h, seed=0):
    """A leafy-green frame with ripe-red discs, plus a flat depth plane."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = 30
    img[..., 1] = 90
    img += rng.integers(0, 25, img.shape, dtype=np.int16).astype(np.uint8)
    yy, xx = np.ogrid[:h, :w]
    for cx, cy, r in DISCS:
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = (205, 35, 30)
    depth = np.full((h, w), 0.30, np.float32)
    depth += rng.normal(0, 0.004, depth.shape).astype(np.float32)
    return img, depth


def bench(name, fn, reps, out):
    fn()                                                   # warm
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    med = S.median(ts)
    out.append((name, med))
    print("  %-36s %8.3f ms   (min %7.3f, n=%d)"
          % (name, med, min(ts), reps))
    return med


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=40,
                    help="repetitions per stage; the MEDIAN is reported")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv if argv is not None else sys.argv[1:])

    w, h = _geometry()
    print("frame %dx%d, from gemini305.yaml (not a literal)" % (w, h))
    if HAVE_CV2:
        try:
            ncuda = cv2.cuda.getCudaEnabledDeviceCount()
        except Exception:                                  # noqa: BLE001
            ncuda = 0
        print("cv2 %s, CUDA devices %d" % (cv2.__version__, ncuda))
        if ncuda == 0:
            print("  (no CUDA in this OpenCV: every stage below is CPU. "
                  "See DESIGN_DECISIONS D-61 for what is and is not available "
                  "in this container.)")
    else:
        print("cv2 ABSENT: the detector is on its pure-python fallback, which "
              "is ~75x slower on colour conversion and ~100x on labelling.")
    print("TIMING PRECONDITION NOT MET: nvpmodel and jetson_clocks are absent "
          "from this container and the governor is schedutil. Treat every "
          "number below as machine-dependent (the development notes).")

    img, depth = make_frame(w, h, args.seed)
    # The detector's own band test, with its shipped defaults so the mask this
    # measures is the mask the node builds.
    from tomato_detector import params as P

    def g(k, fallback):
        # params.DEFAULTS is the node's own default table, so this measures the
        # mask the detector actually builds rather than a second opinion about
        # it. The fallback is only for a key that table stops carrying.
        return P.DEFAULTS.get(k, fallback)

    h1_lo, h1_hi = g("h1_lo", 0), g("h1_hi", 10)
    h2_lo, h2_hi = g("h2_lo", 170), g("h2_hi", 179)
    s_lo, v_lo, v_hi = g("s_lo", 80), g("v_lo", 50), g("v_hi", 255)
    open_px, close_px = g("morph_open_px", 3), g("morph_close_px", 5)
    fill = g("fill_holes", True)
    min_px = g("min_blob_px", 40)

    hsv = hsv_from_rgb(img)

    def bands():
        hh, ss, vv = hsv
        b1 = (hh >= h1_lo) & (hh <= h1_hi)
        b2 = (hh >= h2_lo) & (hh <= h2_hi)
        return (b1 | b2) & (ss >= s_lo) & (vv >= v_lo) & (vv <= v_hi)

    mask0 = bands()

    def morph():
        if not HAVE_CV2:
            return mask0
        m = mask0.astype(np.uint8)
        if open_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px,) * 2)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        if close_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px,) * 2)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        if fill:
            cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cont:
                cv2.drawContours(m, cont, -1, 1, -1)
        return m.astype(bool)

    mask = morph()
    blobs = label_blobs(mask, min_px)

    def geom():
        for npx, us, vs in blobs:
            G.solidity(npx, G.convex_hull_area(us, vs))
            G.circularity(npx, G.mask_perimeter(us, vs, mask.shape))

    def depth_stage():
        for _npx, us, vs in blobs:
            z = depth[vs, us]
            z = z[np.isfinite(z) & (z > 0.04) & (z < 1.0)]
            if z.size:
                np.percentile(z, 20)

    print("\n--- per stage, MEDIAN of %d ---" % args.reps)
    out = []
    bench("1 hsv_from_rgb", lambda: hsv_from_rgb(img), args.reps, out)
    bench("2 hue/sat/val band mask", bands, args.reps, out)
    bench("3 morphology open+close+fill", morph, args.reps, out)
    bench("4 label_blobs", lambda: label_blobs(mask, min_px), args.reps, out)
    bench("5 per-blob geometry (%d blobs)" % len(blobs), geom, args.reps, out)
    bench("6 depth sampling per blob", depth_stage, args.reps, out)
    total = sum(v for _k, v in out)
    print("  %-36s %8.3f ms" % ("TOTAL per-pixel path", total))

    print("\n--- share of the budget, biggest first ---")
    for k, v in sorted(out, key=lambda kv: -kv[1]):
        print("  %-36s %5.1f%%" % (k, 100.0 * v / total))
    print("\nD-60: 67.70 ms -> 13.91 ms on the one-off profiler that made "
          "the before/after pair (same frame, same thresholds, only the hull "
          "and perimeter changed); 12.32 ms from THIS tool on an idle "
          "machine, which reads params.DEFAULTS instead. Those two are not "
          "interchangeable -- compare tool-to-tool. A materially different "
          "total means the frame, the parameters or the machine changed; say "
          "which before quoting it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
