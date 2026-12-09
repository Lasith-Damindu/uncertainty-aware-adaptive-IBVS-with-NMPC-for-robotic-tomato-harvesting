"""Range estimate and its sigma, from stereo depth and from apparent radius.

No ROS. Pure numpy, so the tests run on a laptop.

TWO INDEPENDENT RANGE SOURCES, AND WHY BOTH EXIST
-------------------------------------------------
STEREO. Median of the valid depth pixels inside the blob, with outlier
rejection. It is unbiased and needs no assumption about the fruit -- but a
stereo camera has a depth FLOOR (the Gemini 305's operating minimum, 0.04 m,
from gemini305.yaml) and returns nothing where matching fails, so it can stop
answering during an approach.

RADIUS. Z = fx * R / r_px, from the a-priori fruit radius. It keeps working
for as long as the fruit is in the colour image, which is what lets IBVS servo
all the way in. The
price is an assumption stereo does not make -- that the fruit is the nominal
size -- and a fruit 20% off nominal yields a range 20% off. That error is
measured in the experiments rather than hidden (EXPERIMENTS.md H5).

The two are fused by inverse variance when both are valid, which is also the
only place their DISAGREEMENT is observable. A large gap between them is
evidence about fruit size, and it is logged with both values.

SILHOUETTE BIAS -- APPLY IT BEFORE ANYTHING CONSUMES r
------------------------------------------------------
At the edge of a blob a pixel is part fruit and part background, so it fails
the colour test however the test is tuned, and the mask ends up inside the true
outline by about half a pixel per side. MEASURED against Gazebo over
0.17..0.25 m with the detector's val_min fixed:

    r_blob = 1.011 * r_geometric - 0.945 px,  residual 0.21 px

A constant offset, not a scale error. Left uncorrected it biases RANGE, because
Z = fx*R/r: a fruit at 0.215 m reads as 0.222 m, so a servo converges ~6 mm too
close and a fixed-length advance then drives into the fruit.
"""
import numpy as np

def stereo_depth_floor_m():
    """The camera's stereo depth floor: gemini305.yaml range.operating_min_m.

    Below it the sensor produces no disparity at all -- this is not a tuning
    threshold, it is a property of the hardware, so it is READ from the one
    spec file rather than restated here (D-55). Imported lazily so the pure
    functions below stay importable without the workspace on the path.
    """
    from visual_servo_core.vs_common import load_camera_spec
    return float(load_camera_spec()["range"]["operating_min_m"])


def radius_range(r_px, fx, fruit_radius_m):
    """Z = fx * R / r_px, the range of a sphere of KNOWN radius.

    r_px must already carry the silhouette-bias correction; see the module
    header. Guarded against a zero radius rather than allowed to divide by it.
    """
    r_px = max(float(r_px), 1e-3)
    return float(fx) * float(fruit_radius_m) / r_px


def radius_range_sigma(r_px, fx, fruit_radius_m, sigma_r_px,
                       sigma_fruit_radius_m):
    """1-sigma on the radius-derived range, first-order propagation.

    Z = fx*R/r, so with independent R and r:

        (sigma_Z/Z)^2 = (sigma_R/R)^2 + (sigma_r/r)^2

    The FRUIT-SIZE term usually dominates and is the honest cost of this
    method: a 20% size spread puts 20% on the range no matter how clean the
    image is. Reporting it here is what stops the fused estimate from trusting
    the radius branch more than it deserves.
    """
    r_px = max(float(r_px), 1e-3)
    Z = radius_range(r_px, fx, fruit_radius_m)
    rel = np.hypot(float(sigma_fruit_radius_m) / max(float(fruit_radius_m), 1e-9),
                   float(sigma_r_px) / r_px)
    return float(Z * rel)


def masked_depth(depth, u, v, r_px, frac=0.6, min_px=5, mad_k=3.0,
                 z_min=None, z_max=2.0):
    """Robust depth over a disk inside the blob.

    Returns (Z, sigma_Z, n_used, reason). Z is None when there is no usable
    depth, and `reason` then says why WITH the numbers -- never a bare verdict.

    frac shrinks the sampling disk inside the blob so the rim, where the mask
    is least trustworthy and the surface is most oblique, is excluded.

    Outlier rejection is median + MAD rather than mean + stddev: a single leaf
    or a background pixel that survives the mask is an arbitrarily large
    outlier, and a mean would follow it. MAD is scaled by 1.4826 so that for
    Gaussian noise it estimates the same sigma the stddev would.

    z_min=None means the camera's stereo floor, stereo_depth_floor_m().
    """
    if z_min is None:
        z_min = stereo_depth_floor_m()
    depth = np.asarray(depth)
    h, w = depth.shape[:2]
    rad = max(float(r_px) * float(frac), 1.0)

    u0 = int(max(0, np.floor(u - rad)))
    u1 = int(min(w, np.ceil(u + rad) + 1))
    v0 = int(max(0, np.floor(v - rad)))
    v1 = int(min(h, np.ceil(v + rad) + 1))
    if u1 <= u0 or v1 <= v0:
        return None, None, 0, ("blob centre (%.1f, %.1f) outside the %dx%d "
                               "image" % (u, v, w, h))

    patch = depth[v0:v1, u0:u1].astype(np.float64)
    yy, xx = np.mgrid[v0:v1, u0:u1]
    inside = ((xx - u) ** 2 + (yy - v) ** 2) <= rad ** 2

    finite = np.isfinite(patch)
    in_range = (patch >= z_min) & (patch <= z_max)
    ok = inside & finite & in_range
    n_disk = int(inside.sum())
    n_ok = int(ok.sum())

    if n_ok < min_px:
        n_close = int((inside & finite & (patch < z_min)).sum())
        return None, None, n_ok, (
            "only %d/%d valid depth px (need %d); %d were below the %.2f m "
            "stereo floor" % (n_ok, n_disk, min_px, n_close, z_min))

    vals = patch[ok]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    if mad > 0.0:
        keep = np.abs(vals - med) <= mad_k * mad
        if int(keep.sum()) >= min_px:
            vals = vals[keep]
            med = float(np.median(vals))

    n_final = int(vals.size)
    # Standard error of the median for large n is ~1.2533 sigma/sqrt(n). The
    # sample stddev is used for sigma because after MAD rejection the surviving
    # sample is close to Gaussian.
    sd = float(np.std(vals, ddof=1)) if n_final > 1 else float(mad)
    sigma = 1.2533 * sd / np.sqrt(max(n_final, 1))
    # A floor: the depth image cannot be more certain than its own quantisation
    # and the sensor's declared noise. Without it, a flat patch of a synthetic
    # depth map reports sigma = 0 and the fusion below divides by zero.
    return med, max(sigma, 1e-4), n_final, "ok"


def fuse(z_stereo, sigma_stereo, z_radius, sigma_radius):
    """Inverse-variance fusion of the two range estimates.

    Returns (Z, sigma_Z, source, note) where source is one of the
    VisualFeatures Z_* constants as a plain string, and note carries the
    disagreement between the branches when both are present.

    The disagreement is not cosmetic. Both branches are unbiased under their
    own assumptions, so a gap between them is evidence that one assumption has
    failed -- almost always the a-priori fruit size. Logging it with both
    values is what makes that diagnosable after the fact.
    """
    has_s = z_stereo is not None and sigma_stereo is not None
    has_r = z_radius is not None and sigma_radius is not None

    if has_s and has_r:
        ws = 1.0 / max(sigma_stereo ** 2, 1e-12)
        wr = 1.0 / max(sigma_radius ** 2, 1e-12)
        z = (ws * z_stereo + wr * z_radius) / (ws + wr)
        s = float(np.sqrt(1.0 / (ws + wr)))
        gap = abs(z_stereo - z_radius)
        note = ("stereo=%.4f+/-%.4f radius=%.4f+/-%.4f gap=%.4f m"
                % (z_stereo, sigma_stereo, z_radius, sigma_radius, gap))
        return float(z), s, "FUSED", note
    if has_s:
        return float(z_stereo), float(sigma_stereo), "STEREO", "radius branch unavailable"
    if has_r:
        return float(z_radius), float(sigma_radius), "RADIUS", "stereo branch unavailable"
    return None, None, "UNKNOWN", "no range from either branch"
