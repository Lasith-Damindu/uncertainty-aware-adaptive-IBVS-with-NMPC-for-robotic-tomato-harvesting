"""Size-aware blob gating: is this blob one fruit, none, or several?

Pure functions - no ROS, no OpenCV - so the geometry can be tested standalone
(test_blob_geom.py) and so the detector still has a decision rule when cv2 is
not importable.

WHY n AND NOT A PIXEL CAP
-------------------------
A sphere of radius R at range Z images as a disc of radius

    r_exp = fx * R / Z          A_exp = pi * r_exp**2

so the blob's measured area divided by A_exp estimates how many fruit are in
it:

    n = area_measured / A_exp

That is the whole point. A fixed cap asks "is this blob big?", which a SINGLE
fruit answers yes to as soon as it is close enough - on this rig a 0.020 m
fruit passes a 50 px radius cap at Z = fx*R/50 = 0.140 m, inside the region the
gripper has to work in. n asks "is this blob bigger than one fruit AT THIS
RANGE", which is scale-free and stays correct all the way to contact.

n alone cannot separate one fat fruit from two touching ones, because both
raise the area. Shape does: two merged discs have a waist, so they lose
solidity (area / convex-hull area) and circularity (4*pi*area / perimeter^2)
while a single disc keeps both near 1. So a blob is only called a CLUSTER when
n says "too much area" AND shape says "not one disc".

WHEN Z IS UNKNOWN
-----------------
Below the depth floor there is no Z, so there is no r_exp and no n. The shape
tests still work - they are ratios and need no scale - so classification falls
back to them alone. It never falls back to a pixel cap.
"""
import math

import numpy as np

# Verdicts. Strings rather than an enum so they can go straight into a log
# line and onto the debug image without a lookup table.
ACCEPT = "ACCEPT"
REJECT_SMALL = "REJECT_SMALL"
CLUSTER = "CLUSTER"


def expected_radius_px(fx, fruit_radius_m, z_m):
    """r_exp = fx * R / Z, the pinhole projection of a sphere's radius."""
    if z_m is None or z_m <= 0.0:
        return None
    return fx * fruit_radius_m / z_m


def expected_area_px(r_exp):
    """A_exp = pi * r_exp**2."""
    if r_exp is None or r_exp <= 0.0:
        return None
    return math.pi * r_exp * r_exp


def fruit_count(area_px, r_exp):
    """n = measured area / expected area of one fruit at this range."""
    a_exp = expected_area_px(r_exp)
    if a_exp is None or a_exp <= 0.0:
        return None
    return float(area_px) / a_exp


def circularity(area_px, perimeter_px):
    """4*pi*A / P**2. Exactly 1 for a perfect disc, lower for a waisted one."""
    if perimeter_px is None or perimeter_px <= 0.0:
        return None
    return float(4.0 * math.pi * area_px / (perimeter_px * perimeter_px))


def solidity(area_px, hull_area_px):
    """A / A_hull. Near 1 for a convex blob, lower where a waist cuts in."""
    if hull_area_px is None or hull_area_px <= 0.0:
        return None
    return float(area_px) / float(hull_area_px)


def _row_extremes(us, vs):
    """The leftmost and rightmost pixel of every row, and nothing else.

    EXACT, not an approximation, and that is the whole reason this is allowed
    to exist: a pixel strictly between its row's min and max u lies ON the
    segment joining them, so it is inside any convex set containing both and
    can never be a hull vertex. The hull of the extremes IS the hull of the
    set. Verified on discs r=5..51, two merged discs, a ragged holed disc and
    a random scatter: hull area identical to 1e-9 in all eight.

    WHY IT MATTERS. `convex_hull_area` is a pure-Python monotone chain, so it
    costs O(n log n) Python-level work in n PIXELS. MEASURED on this Jetson at
    the Gemini 305's 640x400 (nvpmodel/jetson_clocks NOT applied - they are
    absent from this container, see the development notes), the detector's per-blob
    geometry stage was 59.9 ms of a 67.7 ms per-pixel budget, and 50.7 ms of
    that was this one function. Reducing the input first leaves the same
    answer for 5.5x (709 px) to 16x (3625 px) less time, and the reduction
    gets CHEAPER relative to the hull as blobs grow, which is exactly when the
    old cost hurt: a fruit at grasp range is the biggest blob in the frame.
    """
    us = np.asarray(us, np.int64)
    vs = np.asarray(vs, np.int64)
    # Sort by row then column so each row's first and last entry are its
    # extremes. lexsort's LAST key is primary, hence (us, vs).
    order = np.lexsort((us, vs))
    u = us[order]
    v = vs[order]
    first = np.ones(len(v), bool)
    first[1:] = v[1:] != v[:-1]
    last = np.ones(len(v), bool)
    last[:-1] = v[1:] != v[:-1]
    keep = first | last
    return u[keep], v[keep]


def convex_hull_area(us, vs):
    """Area of the convex hull of a pixel set, via monotone chain.

    Written out rather than taken from cv2 so solidity survives without it -
    see the module header. Returns None for a degenerate (collinear) set.

    The chain runs on `_row_extremes`, not on every pixel. That is an exact
    reduction, not a sampling one; see its docstring for the argument and for
    what it measured.
    """
    if len(us) == 0:
        return None
    ue, ve = _row_extremes(us, vs)
    pts = sorted(set(zip([float(u) for u in ue], [float(v) for v in ve])))
    if len(pts) < 3:
        return None

    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1]) -
                (a[1] - o[1]) * (b[0] - o[0]))

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None
    # Shoelace. +1 px per side because a pixel set's hull is measured between
    # pixel CENTRES while its area counts whole pixels; without this a solid
    # disc reads solidity > 1 at small radii.
    a = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        a += x1 * y2 - x2 * y1
    area = abs(a) / 2.0
    if area <= 0.0:
        return None
    perim_pad = 0.5 * _hull_perimeter(hull)
    return area + perim_pad + 1.0


def _hull_perimeter(hull):
    p = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        p += math.hypot(x2 - x1, y2 - y1)
    return p


def mask_perimeter(us, vs, shape):
    """Perimeter of a pixel set, as the length of its boundary crack.

    Counts the 4-connected edges that face a non-blob pixel, then scales by
    pi/4. The raw crack length of a digitised disc is its bounding box
    perimeter (8r, the staircase) rather than the true 2*pi*r, and pi/4 is
    exactly that ratio - without it every round blob reads circularity ~0.79
    and would be called a cluster.

    `shape` is still taken, and still ignored for sizing: the scratch buffer
    is the BLOB'S OWN bounding box plus a one-pixel margin, not the frame.
    Sizing it from the frame allocated and scanned 640x400 booleans four times
    PER BLOB to look at a disc a few dozen pixels across - the same mistake
    `label_blobs` documents cropping to the component bbox to avoid. The
    margin is what makes the two identical: every blob pixel keeps a non-blob
    neighbour on each side it had one before, so every crack edge is still
    counted. MEASURED at 640x400, five blobs: 7.2 ms -> 1.3 ms, same answers.
    The parameter is kept so callers do not change and so a future bounds
    check has the frame to check against.
    """
    if len(us) == 0:
        return None
    us = np.asarray(us, np.int64)
    vs = np.asarray(vs, np.int64)
    u0, v0 = us.min(), vs.min()
    h = int(vs.max() - v0) + 1
    w = int(us.max() - u0) + 1
    occ = np.zeros((h + 2, w + 2), dtype=bool)
    occ[vs - v0 + 1, us - u0 + 1] = True
    inner = occ[1:-1, 1:-1]
    edges = ((~occ[:-2, 1:-1]) & inner).sum()      # up
    edges += ((~occ[2:, 1:-1]) & inner).sum()      # down
    edges += ((~occ[1:-1, :-2]) & inner).sum()     # left
    edges += ((~occ[1:-1, 2:]) & inner).sum()      # right
    if edges == 0:
        return None
    return float(edges) * math.pi / 4.0


def nearest_surface_depth(d, max_spread, min_frac=0.15, min_count=5):
    """Depth of the NEAREST coherent surface among the samples in d.

    THE ASYMMETRY THIS RESTS ON: background is always FARTHER than the fruit,
    never nearer. So when a blob's depth samples are contaminated, the
    contamination is on the far side, and the fruit is the nearest cluster that
    has real support.

    A plain median cannot use that. It fails exactly when it matters most - as
    soon as background is more than half the samples the median IS background.
    Measured on this rig, a blob whose fruit sat at 0.24 m returned a median of
    1.417 m, which made r_exp collapse to 4.9 px, n explode to 17, and the blob
    be dropped as an unsplittable cluster.

    Slides a window of width max_spread from the near end and returns the
    median of the first window holding enough samples. max_spread is what a
    single fruit's own surface can span in depth - about its diameter, plus
    sensor noise - so the window cannot straddle fruit AND background.

    min_frac/min_count stop a few speckle pixels in FRONT of the fruit from
    being mistaken for a surface of their own. They are deliberately LOW: the
    two errors are not symmetric. Requiring a lot of support means a badly
    contaminated blob falls back to the background reading, which is the
    failure this function exists to prevent; requiring little means a small
    genuine foreground patch wins, which at worst reports the nearer of two
    fruit. min_count, not min_frac, is what rejects speckle.
    """
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    d.sort()
    need = max(int(min_count), int(np.ceil(min_frac * d.size)))
    if d.size < need:
        return None
    # For each start i, j[i] is one past the last sample within the window.
    j = np.searchsorted(d, d + float(max_spread), side="right")
    counts = j - np.arange(d.size)
    ok = np.nonzero(counts >= need)[0]
    if ok.size == 0:
        return None
    i = int(ok[0])
    return float(np.median(d[i:int(j[i])]))


def classify(n, sol, circ, n_min, n_cluster, solidity_min, circ_min):
    """The decision rule. Returns one of ACCEPT / REJECT_SMALL / CLUSTER.

    n may be None (no depth for this blob), in which case the size tests are
    skipped and shape decides alone - a blob that is badly non-convex is still
    a cluster worth splitting even when its range is unknown.
    """
    if n is not None and n < n_min:
        return REJECT_SMALL

    shape_says_multi = ((sol is not None and sol < solidity_min) or
                        (circ is not None and circ < circ_min))

    if n is None:
        return CLUSTER if shape_says_multi else ACCEPT
    if n > n_cluster and shape_says_multi:
        return CLUSTER
    return ACCEPT
