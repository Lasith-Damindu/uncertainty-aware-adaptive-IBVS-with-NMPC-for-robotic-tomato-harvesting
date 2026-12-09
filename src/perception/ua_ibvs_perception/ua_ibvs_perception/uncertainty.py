"""The confidence vector and the aggregate c that schedules the servo gain.

No ROS. Pure numpy, so the tests run on a laptop.

FOUR COMPONENTS, AND THE HONEST STATE OF EACH ON THIS RIG
---------------------------------------------------------
docs/ua_ibvs/DESIGN_DECISIONS.md D-12 records what was MEASURED about
availability, because two of the four inputs the specification assumes do not
exist here yet:

    c_detector  sim: no score at all (the HSV detector produces a verdict and a
                     solidity, not a probability) -> DECLARED SURROGATE below
                hw:  PotatoDetection.confidence, used directly
    c_heatmap   NOT AVAILABLE anywhere. There is no keypoint model in this
                workspace, no segmentation head, and no tomato weights. It is
                published as NaN.
    c_depth     from sigma_Z, which is real on both paths
    c_temporal  from the tracker's chi-square innovation, free and real

NaN MEANS NOT MEASURED, AND IS NEVER SILENTLY REPLACED
------------------------------------------------------
aggregate() renormalises the weights over the components that are actually
present rather than substituting a neutral 0.5 for the missing one. Those are
NOT the same thing: substituting 0.5 drags the aggregate toward the middle and
makes a fully-confident frame look uncertain, which would then throttle the
gain for a reason that does not exist. This is the no-silent-fallback rule
applied at the level of arithmetic.

If EVERY component is NaN the aggregate is NaN, and the caller must treat that
as a degraded-mode event -- not as zero confidence, and not as one.
"""
import numpy as np

# Chi-square 99th percentile, 2 DOF. Same constant the association gate uses;
# c_temporal is defined against it so that a residual right at the gate maps to
# a known confidence rather than an arbitrary one.
CHI2_2DOF_99 = 9.21034

# Smallest confidence any component may report. Keeps exp() underflow from
# producing an exact 0.0, which is the one value a downstream inverse-variance
# weight would have to special-case. See c_depth_from_sigma.
C_FLOOR = 1e-6


def c_detector_from_score(score):
    """Pass a real detector probability through unchanged, clipped to [0,1]."""
    if score is None or not np.isfinite(score):
        return float("nan")
    return float(np.clip(score, 0.0, 1.0))


def c_detector_surrogate(u_min, v_min, u_max, v_max, k=2.0):
    """DECLARED SURROGATE for a detector that reports no score.

    The simulated HSV detector has no probability to report, and inventing one
    would be exactly the fabricated number the project rules forbid. So this is
    a surrogate with a stated physical basis, and it is labelled as a surrogate
    everywhere it appears.

    BASIS: a tomato is near-spherical, so a clean detection images as a
    near-CIRCULAR blob and its bounding box is near-square. The box departs
    from square in precisely the cases that should lower confidence -- the blob
    is clipped by the frame edge, clipped by the gripper entering the bottom of
    the image, or merged with a neighbouring fruit. So

        c = exp(-k * |ln(w/h)|)

    which is 1.0 at w == h, symmetric under w <-> h (a 2:1 box scores the same
    either way, as it must), and decays smoothly. k is configuration.

    WHAT THIS IS NOT: evidence about ripeness, colour, or whether the blob is a
    tomato at all. It is a shape-consistency check and nothing more. On the
    hardware path c_detector_from_score replaces it entirely.
    """
    w = float(u_max) - float(u_min)
    h = float(v_max) - float(v_min)
    if not np.isfinite(w) or not np.isfinite(h) or w <= 0.0 or h <= 0.0:
        return float("nan")
    return float(np.exp(-float(k) * abs(np.log(w / h))))


def c_depth_from_sigma(sigma_z, sigma_ref_m):
    """Confidence in the range estimate, from its own 1-sigma.

        c = exp(-sigma_Z / sigma_ref)

    sigma_ref is the range uncertainty at which confidence falls to 1/e, and it
    lives in config. Exponential rather than linear so the value stays positive
    across the whole domain: "the range is poor" is not the same statement as
    "there is no measurement", and only the latter is entitled to be NaN.

    FLOORED AT C_FLOOR, and the reason is arithmetic rather than aesthetic.
    exp(-x) underflows to exactly 0.0 in float64 at x > ~745, which for the
    shipped sigma_ref of 10 mm happens at sigma_Z > 7.45 m. A hard 0.0 there is
    indistinguishable from a range measured to be exactly worthless, and it
    would be the only value in this module that is exactly zero -- something a
    downstream inverse-variance weight would have to special-case.

    Beyond the underflow point the ORDERING IS NOT RECOVERABLE: a sigma_Z of
    8 m and one of 80 m both return C_FLOOR. That is acceptable because both
    are far outside the 2.0 m workspace ceiling and mean the same thing
    operationally, but it is stated rather than hidden.
    """
    if sigma_z is None or not np.isfinite(sigma_z):
        return float("nan")
    ref = max(float(sigma_ref_m), 1e-9)
    return float(max(np.exp(-max(float(sigma_z), 0.0) / ref), C_FLOOR))


def c_temporal_from_chi2(chi2):
    """Confidence from the tracker's innovation.

        c = exp(-chi2 / CHI2_2DOF_99)

    A residual sitting exactly on the 99% association gate maps to exp(-1) =
    0.368, which anchors the scale to something meaningful instead of to a
    tuned constant. A perfect prediction maps to 1.0.

    chi2 is None on the frame a track is created -- there is no prediction to
    disagree with yet -- and that is reported as NaN (not measured), not as
    perfect confidence.
    """
    if chi2 is None or not np.isfinite(chi2):
        return float("nan")
    return float(np.exp(-max(float(chi2), 0.0) / CHI2_2DOF_99))


def frame_gain(lam, c_det, detected, lam_min, enabled=True):
    """(lambda, note) for one frame after the non-finite-confidence rule (T2.5).

    A DETECTED feature whose detector confidence is non-finite came from a
    broken detection (NaN score, degenerate box): its confidence is missing,
    not perfect, so the frame takes lam_min. The node used to substitute 1.0
    (full confidence) instead. Frames without a detection (a coasting track)
    are not affected: their missing detector term is dropped by aggregate().
    """
    if enabled and detected and not np.isfinite(c_det):
        return float(lam_min), "detector confidence %r non-finite: lambda_min" % c_det
    return float(lam), "ok"


def aggregate(components, weights):
    """Weighted mean over the components that are actually present.

    components, weights: equal-length sequences. A NaN component is DROPPED and
    the remaining weights are renormalised -- see the module header for why
    that is not the same as substituting a neutral value.

    Returns (c, used_mask, note). note names which components were dropped,
    with their weights, so a log line can say what the aggregate was actually
    computed from.
    """
    comp = np.asarray(components, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if comp.shape != w.shape:
        raise ValueError("components %s and weights %s differ in shape"
                         % (comp.shape, w.shape))

    used = np.isfinite(comp) & (w > 0.0)
    if not used.any():
        return float("nan"), used, "no component available"

    wsum = float(w[used].sum())
    c = float((comp[used] * w[used]).sum() / wsum)

    dropped = np.isfinite(w) & (w > 0.0) & ~np.isfinite(comp)
    note = "ok"
    if dropped.any():
        note = ("dropped %d/%d components (weight %.2f of %.2f), renormalised"
                % (int(dropped.sum()), comp.size, float(w[dropped].sum()),
                   float(w[w > 0.0].sum())))
    return float(np.clip(c, 0.0, 1.0)), used, note


def schedule_lambda(c, lam_min, lam_max, mode="linear", kappa=None,
                    trace_sigma=None):
    """Confidence-scheduled servo gain. DESIGN.md section 3.4.

        linear       lam = lam_min + (lam_max - lam_min) * c
        exponential  lam = lam_max * exp(-kappa * tr(Sigma_s))

    Both are implemented because they are separate claims and the ablation
    switches between them. The exponential form does not read c at all -- it
    reads the trace of the covariance directly -- which is the point: it tests
    whether the aggregation step in aggregate() is buying anything, or whether
    the raw covariance was sufficient all along.

    A NaN confidence yields lam_min, the SAFE end, and the caller is expected
    to log that it happened. Returning lam_max on missing information would be
    the dangerous default.
    """
    if mode == "exponential":
        if kappa is None or trace_sigma is None or not np.isfinite(trace_sigma):
            return float(lam_min)
        return float(np.clip(lam_max * np.exp(-float(kappa) * float(trace_sigma)),
                             lam_min, lam_max))
    if c is None or not np.isfinite(c):
        return float(lam_min)
    return float(lam_min + (lam_max - lam_min) * float(np.clip(c, 0.0, 1.0)))
