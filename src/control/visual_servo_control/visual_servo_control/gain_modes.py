"""How the servo consumes the uncertainty gain (readiness T3.4, report H3).

    gain_mode:=live      the servo's own error-adaptive gain (13), as before;
                         the uncertainty node's gain is not read
    gain_mode:=replaced  lambda_eff := lambda_unc, report (10) -- the direct
                         integration; projected to FAIL the drift criterion,
                         and run as the control arm
    gain_mode:=gated     report (21): lambda_eff * lambda_unc / lambda_max on
                         frames whose innovation chi-square exceeds the gate,
                         lambda_eff unchanged on every other frame

SYNCHRONISATION. The uncertainty node publishes ua_ibvs_msgs/ScheduledGain
per track per frame, stamped with the detection's ACQUISITION stamp. The servo
acts once per detection stamp, so it looks for a gain with exactly its stamp,
and among those the one nearest its target pixel. Not within one apparent
radius of the target = a different fruit = no match.

THE GATE is the tracker's own association gate, chi2(2 dof, 99 %) = 9.21
(blob_track.CHI2_2DOF_99, report (9)); it is not restated.

The step_frac cap still applies after every mode: it is a bound on commanded
image motion per frame (a guard), not part of the gain under test.
"""
import math

from visual_servo_core.blob_track import CHI2_2DOF_99

MODES = ("live", "replaced", "gated")
CHI2_GATE = CHI2_2DOF_99


def match(gains, stamp_ns, uv, max_px):
    """The gain for this frame and target: same stamp, nearest (u, v) within max_px."""
    best = None
    for g in gains:
        if g["stamp_ns"] != stamp_ns:
            continue
        d = math.hypot(g["u"] - uv[0], g["v"] - uv[1])
        if d <= max_px and (best is None or d < best[0]):
            best = (d, g)
    return None if best is None else best[1]


def has_stamp(gains, stamp_ns):
    return any(g["stamp_ns"] == stamp_ns for g in gains)


def apply(mode, lam_eff, gain):
    """(lambda, note). lambda None = no gain for a mode that needs one: hold."""
    if mode == "live":
        return lam_eff, "live"
    if gain is None:
        if mode == "gated":
            # gated is the live law on every frame it cannot judge
            return lam_eff, "gated: no gain this frame, live gain kept"
        return None, "replaced: no gain this frame, holding"
    if mode == "replaced":
        return float(gain["lambda_unc"]), "replaced: lambda_unc %.3f" % gain["lambda_unc"]
    if mode == "gated":
        chi2 = gain["chi2"]
        if chi2 is not None and not math.isnan(chi2) and chi2 > CHI2_GATE:
            f = float(gain["lambda_unc"]) / float(gain["lambda_max"])
            return lam_eff * f, "gated: chi2 %.2f > %.2f, x%.3f" % (chi2, CHI2_GATE, f)
        return lam_eff, "gated: chi2 %s <= %.2f, live" % (
            "nan" if chi2 is None or math.isnan(chi2) else "%.2f" % chi2, CHI2_GATE)
    raise ValueError("gain_mode %r is not one of %s" % (mode, MODES))
