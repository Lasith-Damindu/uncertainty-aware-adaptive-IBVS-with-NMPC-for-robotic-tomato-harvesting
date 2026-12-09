"""Fruit size and ripeness from one RGB-D frame (fruit layer, Phase 4).

ROS-FREE: images in, numbers out, so unit tests, the bench and a live node run
the same code.

PIPELINE
  1. segment(): the fruit is the connected region of valid depth nearest the
     image centre, closer than the background by `bg_margin_m`. Colour is not
     used, so a green fruit on green leaves segments as well as a red one.
  2. size: two independent estimators of the fruit's axes.
       silhouette_axes(): the mask's horizontal and vertical extents, turned
         into radii with the measured centre range D:  r = D t / sqrt(1 + t^2),
         t = extent_px / (2 f), the exact relation for a sphere's limb.
       spheroid_fit(): least-squares spheroid (symmetry axis = camera y,
         i.e. the vertical of a hanging fruit) to the back-projected points.
     The visible cap holds less than half the surface, so the spheroid's
     polar axis is weakly constrained; which estimator is used is decided on
     the TRAINING split, never on the test split.
  3. colour features: robust medians of CIELAB over the eroded mask with
     specular and shadow pixels removed, after a grey-world white balance
     over the whole frame. Features: L*, a*, b*, hue angle, chroma, a*/b*.
  4. classify(): linear discriminant analysis (shared covariance) over the
     standardised features; posterior probabilities via softmax; confidence =
     the top posterior. Trained on rendered fruit of a separate seed.

CAMERA REALISM. randomise_camera() applies per-frame exposure and white
balance gains and sensor noise, and depth_noise() the passive-stereo error
model, so classification is tested against what a real camera would vary.
"""
import json
import math

import numpy as np

STAGES = ("green", "breaker", "turning", "pink", "light_red", "red")
FEATURES = ("L", "a", "b", "hue_deg", "chroma", "a_over_b")
_D65 = np.array([0.95047, 1.0, 1.08883])
_M_RGB2XYZ = np.array([[0.4124, 0.3576, 0.1805],
                       [0.2126, 0.7152, 0.0722],
                       [0.0193, 0.1192, 0.9505]])


# -------------------------------------------------------------------- colour
def srgb_to_lab(rgb):
    """Vectorised sRGB [0,1] (..., 3) -> CIELAB (D65). CIE 15:2004."""
    c = np.asarray(rgb, float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M_RGB2XYZ.T / _D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def grey_world(rgb):
    """Per-channel gains that make the frame's mean grey (Buchsbaum 1980).
    Returns the balanced image in [0,1] and the gains."""
    img = np.asarray(rgb, float)
    m = img.reshape(-1, 3).mean(axis=0)
    g = m.mean() / np.maximum(m, 1e-6)
    return np.clip(img * g, 0.0, 1.0), g


def reference_balance(rgb, mask, depth, ref_rgb, bg_quantile=90):
    """Von Kries correction against a KNOWN reference material: per-channel
    gains that map the background's median colour to ref_rgb (the leaf
    colour in tomato_biophysics.yaml). The background is the non-fruit pixels
    at the far depth band (>= the bg_quantile depth less 5 cm). Unlike grey
    world it does not assume the scene averages to grey, which a canopy of
    leaves does not. SIM-TO-REAL: a real canopy's leaf colour varies; a field
    system would calibrate it per site or carry a colour reference."""
    img = np.asarray(rgb, float)
    d = np.asarray(depth, float)
    valid = np.isfinite(d)
    far = valid & ~np.asarray(mask, bool) & (d >= np.nanpercentile(d[valid], bg_quantile) - 0.05)
    if far.sum() < 100:
        return grey_world(img)
    med = np.median(img[far], axis=0)
    g = np.asarray(ref_rgb, float) / np.maximum(med, 1e-6)
    return np.clip(img * g, 0.0, 1.0), g


def patch_balance(rgb, patch_box, albedo_rgb, min_px=30):
    """Von Kries correction against a grey card of KNOWN albedo placed beside
    the fruit (v4, Task 5): gains = albedo / median(card pixels). Unlike the
    leaf backdrop the card is at the fruit's range, so a point light's fall-off
    and colour reach both alike. patch_box = (u0, u1, v0, v1) pixel bounds of
    the card's interior (fruit_perception.patch_box). None when the card is
    not visible enough; the caller then has no 'patch' features.
    SIM-TO-REAL: a real card fades and gets dirty; re-measure its albedo."""
    if patch_box is None:
        return None
    u0, u1, v0, v1 = (int(round(v)) for v in patch_box)
    img = np.asarray(rgb, float)
    h, w = img.shape[:2]
    u0, u1, v0, v1 = max(0, u0), min(w, u1), max(0, v0), min(h, v1)
    if (u1 - u0) * (v1 - v0) < min_px:
        return None
    med = np.median(img[v0:v1, u0:u1].reshape(-1, 3), axis=0)
    if (med < 0.02).any() or (med > 0.98).any():
        return None                     # a black or clipped card says nothing
    g = np.asarray(albedo_rgb, float) / med
    return np.clip(img * g, 0.0, 1.0), g


def patch_box(K, centre_cam_m, size_m, shrink=0.6):
    """Pixel bounds of a camera-facing square card. centre_cam_m: its centre in
    the OPTICAL frame (x right, y down, z forward), m. shrink keeps only the
    central fraction, clear of the card's edges."""
    fx, fy, cx, cy = K
    x, y, z = centre_cam_m
    hu = 0.5 * shrink * size_m * fx / z
    hv = 0.5 * shrink * size_m * fy / z
    u, v = cx + fx * x / z, cy + fy * y / z
    return (u - hu, u + hu, v - hv, v + hv)


WB_MODES = ("none", "grey", "leaf", "patch")


def randomise_camera(rgb, rng, exposure=(0.6, 1.5), wb=(0.85, 1.15), noise_std=0.005):
    """Exposure gain, per-channel white-balance gain and Gaussian sensor noise,
    applied to a linear-ish [0,1] frame and re-clipped (saturation included)."""
    img = np.asarray(rgb, float)
    g = rng.uniform(*exposure) * rng.uniform(*wb, size=3)
    out = img * g + rng.normal(0.0, noise_std, img.shape)
    return np.clip(out, 0.0, 1.0), g


def depth_noise(depth, rng, rel_error, at_range_m, at_width_px, width_px):
    """Passive-stereo depth error, sigma = rel_error * z * (z / at_range) *
    (at_width / width): error grows with z^2 and with coarser disparity."""
    z = np.asarray(depth, float)
    sigma = rel_error * z * (z / at_range_m) * (at_width_px / float(width_px))
    out = z + rng.normal(0.0, 1.0, z.shape) * sigma
    out[~np.isfinite(z)] = np.nan
    return out


# ---------------------------------------------------------------- geometry
def segment(depth, bg_margin_m=0.05, seed_window_px=40, max_step_m=0.015):
    """Mask of the fruit: the region connected to the nearest valid pixel in a
    central window, in front of the background by bg_margin_m, grown only
    across neighbours whose depth differs by less than max_step_m (so an
    object BEHIND the fruit that overlaps it in the image is not absorbed).
    4-connected flood fill."""
    d = np.asarray(depth, float)
    h, w = d.shape
    valid = np.isfinite(d) & (d > 0)
    if not valid.any():
        return np.zeros_like(valid)
    bg = np.nanpercentile(d[valid], 90)
    cy, cx = h // 2, w // 2
    win = valid[cy - seed_window_px:cy + seed_window_px, cx - seed_window_px:cx + seed_window_px]
    if not win.any():
        return np.zeros_like(valid)
    sub = np.where(win, d[cy - seed_window_px:cy + seed_window_px,
                          cx - seed_window_px:cx + seed_window_px], np.inf)
    sy, sx = np.unravel_index(np.argmin(sub), sub.shape)
    seed = (cy - seed_window_px + sy, cx - seed_window_px + sx)
    fg = valid & (d < bg - bg_margin_m)
    mask = np.zeros_like(fg)
    if not fg[seed]:
        return mask
    stack = [seed]
    mask[seed] = True
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if (0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not mask[ny, nx]
                    and abs(d[ny, nx] - d[y, x]) < max_step_m):
                mask[ny, nx] = True
                stack.append((ny, nx))
    return mask


def backproject(depth, mask, fx, fy, cx, cy):
    v, u = np.nonzero(mask)
    z = depth[v, u]
    return np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z])


def silhouette_axes(depth, mask, fx, fy):
    """(r_equatorial, r_polar, centre range D). D = nearest surface + r."""
    v, u = np.nonzero(mask)
    if len(u) < 20:
        return None
    w_px = u.max() - u.min() + 1
    h_px = v.max() - v.min() + 1
    z_front = float(np.nanpercentile(depth[v, u], 2))

    def radius(ext, f, D):
        t = ext / (2.0 * f)
        return D * t / math.sqrt(1.0 + t * t)
    # D depends on r; two fixed-point passes converge to < 0.1 mm here.
    r = radius(w_px, fx, z_front)
    for _ in range(3):
        D = z_front + r
        r = radius(w_px, fx, D)
    c = radius(h_px, fy, z_front + r)
    return r, c, z_front + r


def spheroid_fit(points):
    """Least squares A(x^2+z^2) + B y^2 + Dx + Ey + Fz = 1 (axis along y).
    Returns (r_equatorial, r_polar, centre) or None if not an ellipsoid."""
    p = np.asarray(points, float)
    if len(p) < 30:
        return None
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    M = np.column_stack([x * x + z * z, y * y, x, y, z])
    sol, *_ = np.linalg.lstsq(M, np.ones(len(p)), rcond=None)
    A, B, D, E, F = sol
    if A == 0 or B == 0:
        return None
    x0, y0, z0 = -D / (2 * A), -E / (2 * B), -F / (2 * A)
    # A((x-x0)^2 + (z-z0)^2) + B(y-y0)^2 = K. With the camera (the origin)
    # outside the fruit, normalising the constant to 1 makes A, B and K all
    # NEGATIVE; an ellipsoid only needs the three to share a sign.
    K = 1.0 + A * (x0 * x0 + z0 * z0) + B * y0 * y0
    if K / A <= 0 or K / B <= 0:
        return None
    return math.sqrt(K / A), math.sqrt(K / B), np.array([x0, y0, z0])


# ------------------------------------------------------------------ features
def colour_features(rgb, mask, erode_px=3, spec_v=0.97, shadow_L=12.0, lit_fraction=0.5):
    """Robust CIELAB medians of the fruit's interior. rgb in [0,1].
    Only the brightest lit_fraction of the remaining pixels is used: the
    shaded side's colour is mostly the shadow's, not the skin's."""
    m = np.asarray(mask, bool).copy()
    for _ in range(erode_px):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    px = np.asarray(rgb, float)[m]
    if len(px) < 10:
        px = np.asarray(rgb, float)[np.asarray(mask, bool)]
    if len(px) == 0:
        return None
    lab = srgb_to_lab(px)
    keep = (px.max(axis=1) < spec_v) & (lab[:, 0] > shadow_L)
    if keep.sum() >= 10:
        lab = lab[keep]
    if lit_fraction < 1.0 and len(lab) >= 20:
        lab = lab[lab[:, 0] >= np.quantile(lab[:, 0], 1.0 - lit_fraction)]
    L, a, b = np.median(lab, axis=0)
    return dict(L=float(L), a=float(a), b=float(b),
                hue_deg=float(math.degrees(math.atan2(b, a))),
                chroma=float(math.hypot(a, b)),
                a_over_b=float(a / b) if abs(b) > 1e-6 else float(np.sign(a) * 1e3))


def feature_vector(f, names=FEATURES):
    return np.array([f[k] for k in names], float)


#: Illuminant descriptors: log of the white-balance gains. They let the
#: classifier condition on the light the frame was taken under.
GAIN_FEATURES = ("log_gain_r", "log_gain_g", "log_gain_b")


# --------------------------------------------------------------- classifier
class RipenessLDA:
    """Discriminant analysis over standardised colour features.
    kind="lda": one shared covariance; kind="qda": one per stage."""

    def __init__(self, stages=STAGES, reg=1e-3, temperature=1.0, kind="lda",
                 features=FEATURES):
        self.stages = list(stages)
        self.reg = reg
        self.T = temperature
        self.kind = kind
        self.features = tuple(features)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu_x, self.sd_x = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_x) / self.sd_x
        idx = np.array([self.stages.index(s) for s in y])
        self.means = np.array([Z[idx == k].mean(0) for k in range(len(self.stages))])
        R = Z - self.means[idx]
        n = Z.shape[1]
        if self.kind == "qda":
            Ss = [np.cov(R[idx == k].T) + self.reg * np.eye(n) for k in range(len(self.stages))]
            self.Si = np.array([np.linalg.inv(S) for S in Ss])
            self.logdet = np.array([np.linalg.slogdet(S)[1] for S in Ss])
        else:
            S = R.T @ R / max(1, len(Z) - len(self.stages)) + self.reg * np.eye(n)
            self.Si = np.linalg.inv(S)
            self.logdet = np.zeros(len(self.stages))
        self.priors = np.log(np.bincount(idx, minlength=len(self.stages)) / len(idx) + 1e-12)
        return self

    def proba(self, x):
        z = (np.asarray(x, float) - self.mu_x) / self.sd_x
        Si = self.Si if self.kind == "qda" else [self.Si] * len(self.means)
        d = np.array([-0.5 * ((z - m) @ S @ (z - m) + ld)
                      for m, S, ld in zip(self.means, Si, self.logdet)]) + self.priors
        e = np.exp((d - d.max()) / self.T)
        p = e / e.sum()
        return {s: float(v) for s, v in zip(self.stages, p)}

    decision = "map"

    def predict(self, x):
        p = self.proba(x)
        best = decide(p, self.stages, self.decision)
        return best, p[best], p

    def to_json(self):
        return json.dumps(dict(stages=self.stages, reg=self.reg, T=self.T, kind=self.kind,
                               mu_x=self.mu_x.tolist(), sd_x=self.sd_x.tolist(),
                               means=self.means.tolist(), Si=self.Si.tolist(),
                               logdet=self.logdet.tolist(),
                               priors=self.priors.tolist(), features=list(self.features),
                               decision=self.decision))

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        unknown = set(d["features"]) - set(FEATURES) - set(GAIN_FEATURES)
        if unknown:
            raise ValueError("model uses unknown features %s" % sorted(unknown))
        m = cls(d["stages"], d["reg"], d["T"], d.get("kind", "lda"), d["features"])
        for k in ("mu_x", "sd_x", "means", "Si", "priors"):
            setattr(m, k, np.array(d[k]))
        m.logdet = np.array(d.get("logdet", [0.0] * len(m.stages)))
        m.decision = d.get("decision", "map")
        return m


DECISIONS = ("map", "median")


def decide(probs, stages, rule="map"):
    """Stage from a posterior. map: the most probable. median: the posterior
    median, which minimises the EXPECTED STAGE DISTANCE E|k - j| (stages are
    ordered; a two-stage miss costs twice a one-stage miss)."""
    if rule == "map":
        return max(probs, key=probs.get)
    if rule != "median":
        raise ValueError("decision %r not in %s" % (rule, DECISIONS))
    c = 0.0
    for s in stages:
        c += probs[s]
        if c >= 0.5:
            return s
    return stages[-1]


class RipenessOrdinal:
    """Proportional-odds (cumulative logit) model over standardised features,
    McCullagh 1980: P(stage <= k | x) = sigmoid(theta_k - w.z), theta
    increasing. One weight vector for the whole ripeness axis, so it can only
    order stages, never confuse green with red without passing the stages in
    between. L2 penalty `reg` on w. Same interface as RipenessLDA."""

    kind = "ordinal"

    def __init__(self, stages=STAGES, reg=1e-2, features=FEATURES, decision="median"):
        self.stages = list(stages)
        self.reg = reg
        self.features = tuple(features)
        self.decision = decision

    def _cum(self, Z, w, theta):
        return 1.0 / (1.0 + np.exp(-(theta[None, :] - (Z @ w)[:, None])))

    @staticmethod
    def _theta(params, K):
        t = params[:1]
        return np.concatenate([t, t + np.cumsum(np.exp(params[1:K - 1]))])

    def fit(self, X, y):
        from scipy.optimize import minimize
        X = np.asarray(X, float)
        self.mu_x, self.sd_x = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_x) / self.sd_x
        K, n = len(self.stages), Z.shape[1]
        idx = np.array([self.stages.index(s) for s in y])

        def nll(params):
            theta = self._theta(params[:K - 1], K)
            w = params[K - 1:]
            C = np.hstack([np.zeros((len(Z), 1)), self._cum(Z, w, theta), np.ones((len(Z), 1))])
            p = C[np.arange(len(Z)), idx + 1] - C[np.arange(len(Z)), idx]
            return -np.log(np.maximum(p, 1e-12)).sum() + self.reg * (w @ w)
        x0 = np.concatenate([[-(K - 1) / 2.0], np.zeros(K - 2), np.zeros(n)])
        res = minimize(nll, x0, method="L-BFGS-B", options=dict(maxiter=2000))
        self.theta = self._theta(res.x[:K - 1], K)
        self.w = res.x[K - 1:]
        return self

    def proba(self, x):
        z = (np.asarray(x, float) - self.mu_x) / self.sd_x
        c = np.concatenate([[0.0], self._cum(z[None, :], self.w, self.theta)[0], [1.0]])
        p = np.maximum(np.diff(c), 0.0)
        p = p / p.sum()
        return {s: float(v) for s, v in zip(self.stages, p)}

    def predict(self, x):
        p = self.proba(x)
        best = decide(p, self.stages, self.decision)
        return best, p[best], p

    def to_json(self):
        return json.dumps(dict(kind="ordinal", stages=self.stages, reg=self.reg,
                               mu_x=self.mu_x.tolist(), sd_x=self.sd_x.tolist(),
                               theta=self.theta.tolist(), w=self.w.tolist(),
                               features=list(self.features), decision=self.decision))

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        m = cls(d["stages"], d["reg"], d["features"], d.get("decision", "median"))
        for k in ("mu_x", "sd_x", "theta", "w"):
            setattr(m, k, np.array(d[k]))
        return m


def load_model(text):
    """A ripeness model from its JSON, whichever class wrote it."""
    if json.loads(text).get("kind") == "ordinal":
        return RipenessOrdinal.from_json(text)
    return RipenessLDA.from_json(text)


# -------------------------------------------------------------- one frame
def balance(rgb, mask, depth, mode, ref_rgb=None, return_gains=False, patch=None):
    """patch: (patch_box, albedo_rgb) for mode 'patch'. Raises LookupError when
    the card cannot be used (the caller reports it, never falls back silently)."""
    if mode == "grey":
        img, g = grey_world(rgb)
    elif mode == "leaf":
        img, g = reference_balance(rgb, mask, depth, ref_rgb)
    elif mode == "patch":
        r = patch_balance(rgb, *patch) if patch else None
        if r is None:
            raise LookupError("reference card not usable (box %s)"
                              % (patch[0] if patch else None,))
        img, g = r
    elif mode == "none":
        img, g = np.asarray(rgb, float), np.ones(3)
    else:
        raise ValueError("white balance mode %r not in %s" % (mode, WB_MODES))
    return (img, g) if return_gains else img


def with_gains(f, gains):
    """Colour features plus the illuminant descriptors (GAIN_FEATURES)."""
    if f is None:
        return None
    out = dict(f)
    out.update(zip(GAIN_FEATURES, np.log(np.maximum(np.asarray(gains, float), 1e-6))))
    return out


def estimate(rgb, depth, K, model=None, white_balance="grey", size_method="silhouette",
             bg_margin_m=0.05, max_step_m=0.015, ref_rgb=None, all_features=False,
             lit_fraction=0.5, patch=None):
    """Everything the grasp policy needs from one frame, or None + reason.
    all_features: also return the colour features under every WB mode (used
    to select the mode on the training split)."""
    fx, fy, cx, cy = K
    mask = segment(depth, bg_margin_m, max_step_m=max_step_m)
    if mask.sum() < 50:
        return None, "segmentation: %d px < 50" % int(mask.sum())
    try:
        img, gains = balance(rgb, mask, depth, white_balance, ref_rgb, return_gains=True,
                             patch=patch)
    except LookupError as e:
        return None, "white balance %s: %s" % (white_balance, e)
    sil = silhouette_axes(depth, mask, fx, fy)
    sph = spheroid_fit(backproject(depth, mask, fx, fy, cx, cy))
    if size_method == "spheroid" and sph is not None:
        r_eq, r_pol = sph[0], sph[1]
    elif sil is not None:
        r_eq, r_pol = sil[0], sil[1]
    else:
        return None, "no size estimate"
    feats = with_gains(colour_features(img, mask, lit_fraction=lit_fraction), gains)
    out = dict(mask_px=int(mask.sum()), r_equatorial_m=float(r_eq), r_polar_m=float(r_pol),
               silhouette=sil[:2] if sil else None, spheroid=sph[:2] if sph else None,
               features=feats)
    if all_features:
        out["features_by_wb"] = {}
        for m in WB_MODES:
            try:
                b = balance(rgb, mask, depth, m, ref_rgb, patch=patch)
            except (LookupError, TypeError, ValueError):
                continue                        # no card / no leaf reference
            out["features_by_wb"][m] = colour_features(b, mask, lit_fraction=lit_fraction)
    if model is not None and feats is not None:
        stage, conf, probs = model.predict(feature_vector(feats, model.features))
        out.update(stage=stage, confidence=conf, stage_probs=probs)
    return out, ""
