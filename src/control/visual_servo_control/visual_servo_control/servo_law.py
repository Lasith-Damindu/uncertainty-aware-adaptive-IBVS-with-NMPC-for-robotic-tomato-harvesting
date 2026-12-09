"""The servo law's gain schedule, ONE implementation for the node and the
kinematic study (readiness E1 / C1 rebuild).

Adaptive lambda, report (13), capped by the step fraction:

    lambda(e) = (lambda_0 - lambda_inf) exp(-lambda_dot_0 |e| / (lambda_0 - lambda_inf))
                + lambda_inf
    lambda_eff = min(lambda(e), step_frac * r / (|e| dt))

With the adaptive schedule off, the constant lambda is capped the same way.
This is exactly the arithmetic that was inline in ibvs_node._tick; it was
moved here unchanged so the C1 kinematic study cannot drift from the node.
"""
import math


def gain(e_norm, dt, r_px, lam, lam_0, lam_inf, lam_dot_0, adaptive, step_frac):
    """lambda_eff for one frame."""
    if adaptive and lam_0 is not None and lam_inf is not None and lam_dot_0 is not None:
        lam_diff = lam_0 - lam_inf
        if lam_diff > 1e-6:
            lam_a = lam_diff * math.exp(-(lam_dot_0 / lam_diff) * e_norm) + lam_inf
        else:
            lam_a = lam_inf
        if dt > 1e-6:
            return min(lam_a, step_frac * r_px / (max(e_norm, 1e-6) * dt))
        return lam_a
    lam_eff = lam
    if e_norm > 1e-6 and dt > 1e-6:
        lam_eff = min(lam, step_frac * r_px / (e_norm * dt))
    return lam_eff
