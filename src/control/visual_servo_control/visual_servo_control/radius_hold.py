"""Per-fruit radius held for the range hand-off (readiness plan T3.1, report H1).

THE PROBLEM. Below the depth floor, or wherever depth drops out, range comes
from the apparent size: Z = fx*R/r, report equation (3). R is the cultivar
prior, 27.35 mm, while the spawned Bathiya fruit span 24.1-29.1 mm, so the
range is biased by R_prior/R_true -- up to 13 % -- exactly when the jaw is
closest. The kinematic study C1 measured 23.8 mm of axial error from that alone.

THE METHOD, report equation (19). While depth is valid each frame inverts (3)
for this fruit's own radius, R_hat = r*Z_d/fx. The median over the target's
frames replaces the prior in (3) once enough frames are in.

Z_d MUST NOT CARRY THE PRIOR. The detector measures the fruit's FRONT surface
and pushes its 3-D point along the viewing ray by the NOMINAL radius
(tomato_detector_node, "SURFACE -> CENTRE"). Using that point's range as Z_d
would put R_prior back into R_hat. So the push is undone exactly
(surface_range_from_centre_point) and the centre range is solved from the
blob's own size: with Z_c = Z_s + R and R = r*Z_c/fx,

    R_hat = r * Z_s / (fx - r)                                     (19)

which is (19) with Z_d the centre range, free of the prior.

LOW-VISIBILITY FRAMES ARE EXCLUDED (report IX-B, "Risk"). A partly occluded
blob is smaller, so it biases R_hat LOW. The servo cannot see ground-truth
visibility (15), so two image-side tests stand in for it:
  * the blob touches the image border -> clipped, rejected;
  * the bounding-box aspect min(w,h)/max(w,h) is below min_aspect. A disc
    with a cap of depth h hidden by a straight edge loses h from one side, so
    r = (w+h)/4 falls by h/4 and R_hat by (1-aspect)/2. min_aspect = 0.90
    bounds that bias at 5 %, the single-frame noise the report projects at the
    calibration range (4.9 %, IX-B); a stricter value needs the 0.95 px
    silhouette correction calibrated first (Table XV).
"""
import math

import numpy as np


def surface_range_from_centre_point(p_cam, prior_radius_m):
    """Optical-axis depth of the front surface, undoing the detector's push.

    p_cam: the detection's 3-D point in the camera optical frame, i.e. the
    surface point moved prior_radius_m along its viewing ray. Returns the
    surface point's z, or None when the point cannot be a pushed surface.
    """
    p = np.asarray(p_cam, dtype=float)
    n = float(np.linalg.norm(p))
    if n <= prior_radius_m or p[2] <= 0.0:
        return None
    return float(p[2] * (n - prior_radius_m) / n)


def radius_from_depth(r_px, z_surface_m, fx):
    """Implements Eq. (19): R_hat = r*Z_d/fx with Z_d = Z_s + R_hat (centre)."""
    if r_px <= 0.0 or z_surface_m <= 0.0 or r_px >= fx:
        return None
    return float(r_px * z_surface_m / (fx - r_px))


def visible_enough(u_min, v_min, u_max, v_max, width, height, min_aspect,
                   border_px=1.0):
    """(ok, reason): whether this blob may calibrate the radius."""
    if (u_min < border_px or v_min < border_px
            or u_max > width - 1 - border_px or v_max > height - 1 - border_px):
        return False, "blob touches the image border"
    w, h = u_max - u_min, v_max - v_min
    if min(w, h) <= 0.0:
        return False, "empty box"
    aspect = min(w, h) / max(w, h)
    if aspect < min_aspect:
        return False, "aspect %.3f < min_aspect %.3f" % (aspect, min_aspect)
    return True, "aspect %.3f" % aspect


def predicted_radius_px(fx, radius_m, fruit_base, R_opt, p_cam, z_min=0.02):
    """D-85: the apparent radius a fruit of radius_m at fruit_base (base_link)
    should have from the camera at (R_opt, p_cam): r = fx * R / Z, Z its
    optical-axis depth. None when the fruit is not in front of the camera.
    Used in place of a clipped or partly hidden blob's measured size, which is
    smaller than the disc and so reads the range long."""
    z = float((np.asarray(R_opt, float).T @ (np.asarray(fruit_base, float)
                                             - np.asarray(p_cam, float)))[2])
    if z <= z_min:
        return None
    return float(fx * radius_m / z)


def fused_range(z_stereo, z_radius, r_px, fx, baseline_m, sigma_disp_px, sigma_r_px):
    """D-86: inverse-variance mean of a stereo range and a radius range.

        stereo  Z = fx b / disp  ->  sigma_Z = Z^2 sigma_d / (fx b)
        radius  Z = fx R / r     ->  sigma_Z = Z sigma_r / r

    Returns (Z, weight of the stereo term). The caller must only fuse a radius
    range built with the fruit's OWN radius: with the cultivar prior that term
    is biased by R_prior / R_true and the mean is worse than stereo alone."""
    s_st = z_stereo ** 2 * sigma_disp_px / max(fx * baseline_m, 1e-12)
    s_ra = z_radius * sigma_r_px / max(r_px, 1e-9)
    w_st, w_ra = 1.0 / max(s_st, 1e-12) ** 2, 1.0 / max(s_ra, 1e-12) ** 2
    return float((w_st * z_stereo + w_ra * z_radius) / (w_st + w_ra)), float(w_st / (w_st + w_ra))


class RadiusHold:
    """Median of the per-frame R_hat for ONE target; reset when it changes."""

    def __init__(self, prior_m, min_frames, lo_m, hi_m):
        self.prior = float(prior_m)
        self.min_frames = int(min_frames)
        # Plausibility bounds: a sample outside them is a depth or blob error,
        # not a fruit (params: the same 0.004..0.060 m range as fruit_radius_m).
        self.lo, self.hi = float(lo_m), float(hi_m)
        self.target = None
        self.samples = []
        self.rejected = {}

    def reset(self, target=None):
        self.target = target
        self.samples = []
        self.rejected = {}

    def offer(self, target, r_hat, ok=True, reason=""):
        """Add one frame's estimate (or count why it was refused)."""
        if target != self.target:
            self.reset(target)
        if not ok or r_hat is None:
            key = reason.split(" ")[0] if reason else "no_depth"
            self.rejected[key] = self.rejected.get(key, 0) + 1
            return False
        if not (self.lo <= r_hat <= self.hi):
            self.rejected["implausible"] = self.rejected.get("implausible", 0) + 1
            return False
        self.samples.append(float(r_hat))
        return True

    def estimate(self):
        """The held R_hat, or None until min_frames samples are in."""
        if len(self.samples) < self.min_frames:
            return None
        return float(np.median(self.samples))

    def radius(self):
        """What equation (3) should use now: R_hat once held, else the prior."""
        r = self.estimate()
        return self.prior if r is None else r

    def report(self):
        r = self.estimate()
        return {"target": self.target, "R_hat_m": r, "prior_m": self.prior,
                "n": len(self.samples), "min_frames": self.min_frames,
                "spread_m": (float(np.percentile(self.samples, 75)
                                   - np.percentile(self.samples, 25))
                             if self.samples else None),
                "rejected": dict(self.rejected),
                "in_use": r is not None and not math.isnan(r)}
