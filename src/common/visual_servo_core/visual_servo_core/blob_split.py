"""Split a merged fruit blob into one pixel group per fruit.

Separate from blob_geom.py because this is the only part of the detector that
wants OpenCV, and separate from the node so it can be exercised without a ROS
master (see test_blob_split.py).

THE IMPORT IS GUARDED ON PURPOSE. Everything else in the detector is
hand-written numpy precisely so that a cv2 problem can never take a launch down
- see hsv_from_rgb and label_blobs in tomato_detector_sim_node.py. Without cv2
the detector still classifies blobs and still REPORTS clusters; it just cannot
split them, and it says so.

TWO METHODS, IN ORDER
  Hough       a truss of touching spheres is exactly what circle-fitting is
              good at, and it recovers fruit whose silhouettes overlap - where
              there is no waist for a shape method to find.
  Watershed   distance transform, seed at half the peak distance, flood. Needs
              no radius prior, so it still works when r_exp is unavailable or
              the fruit are not the nominal size.

Only when BOTH fail may the caller drop the blob, and it must say so.
"""
import numpy as np

try:
    import cv2
    HAVE_CV2 = True
    CV2_ERR = None
except Exception as _exc:                              # noqa: BLE001
    cv2 = None
    HAVE_CV2 = False
    CV2_ERR = _exc

# A recovered fragment smaller than this is segmentation noise, not a fruit.
MIN_PIECE_PX = 20


def split_blob(us, vs, r_exp, shape=None):
    """Return [(npx, us, vs), ...] with len >= 2, or None if both methods fail."""
    if not HAVE_CV2:
        return None

    u0, v0 = int(us.min()), int(vs.min())
    pad = max(3, int(round(0.3 * r_exp))) if r_exp else 3
    h = int(vs.max()) - v0 + 1 + 2 * pad
    w = int(us.max()) - u0 + 1 + 2 * pad
    if h < 5 or w < 5 or h * w > 4000000:
        return None

    sub = np.zeros((h, w), dtype=np.uint8)
    sub[np.asarray(vs) - v0 + pad, np.asarray(us) - u0 + pad] = 255
    off_u, off_v = u0 - pad, v0 - pad

    groups = None
    if r_exp is not None and r_exp >= 3.0:
        groups = _split_hough(sub, us, vs, off_u, off_v, r_exp)
    if groups is None:
        groups = _split_watershed(sub, us, vs, off_u, off_v)
    return groups


def _assign(centres, us, vs):
    """Voronoi-assign the blob's pixels to the nearest recovered centre."""
    if len(centres) < 2:
        return None
    cu = np.array([c[0] for c in centres], dtype=np.float64)
    cv_ = np.array([c[1] for c in centres], dtype=np.float64)
    d2 = ((us[:, None] - cu[None, :]) ** 2 +
          (vs[:, None] - cv_[None, :]) ** 2)
    who = np.argmin(d2, axis=1)
    groups = []
    for i in range(len(centres)):
        sel = who == i
        if sel.sum() >= MIN_PIECE_PX:
            groups.append((int(sel.sum()), us[sel], vs[sel]))
    return groups if len(groups) >= 2 else None


def _split_hough(sub, us, vs, off_u, off_v, r_exp):
    # Blurred because HOUGH_GRADIENT runs Canny internally, and a hard binary
    # edge gives it a single-pixel gradient ring that scores poorly.
    img = cv2.GaussianBlur(sub, (0, 0), max(1.0, 0.25 * r_exp))
    circles = cv2.HoughCircles(
        img, cv2.HOUGH_GRADIENT, dp=1.0,
        minDist=max(4.0, 0.8 * r_exp),
        param1=80, param2=max(8.0, 0.55 * r_exp),
        minRadius=int(max(2, round(0.7 * r_exp))),
        maxRadius=int(round(1.4 * r_exp)))
    if circles is None or circles.shape[1] < 2:
        return None
    return _assign([(c[0] + off_u, c[1] + off_v) for c in circles[0]], us, vs)


def _split_watershed(sub, us, vs, off_u, off_v):
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return None
    # Half the peak distance: for two equal touching discs the waist sits
    # exactly there, so this yields two seeds on a pair and one on a single.
    _, fg = cv2.threshold(dist, 0.5 * float(dist.max()), 255,
                          cv2.THRESH_BINARY)
    fg = fg.astype(np.uint8)
    n_lbl, lbl = cv2.connectedComponents(fg)
    if n_lbl - 1 < 2:
        return None

    markers = (lbl + 1).astype(np.int32)
    markers[(sub > 0) & (fg == 0)] = 0          # unknown: let watershed decide
    markers[sub == 0] = 1                       # background
    cv2.watershed(cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR), markers)

    groups = []
    for k in range(2, n_lbl + 1):
        sel_img = markers == k
        if not sel_img.any():
            continue
        sel = sel_img[np.asarray(vs) - off_v, np.asarray(us) - off_u]
        if sel.sum() >= MIN_PIECE_PX:
            groups.append((int(sel.sum()), us[sel], vs[sel]))
    return groups if len(groups) >= 2 else None
