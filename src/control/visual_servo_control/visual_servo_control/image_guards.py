"""The servo's two image-space guards, as pure functions (readiness T2.2).

Both were declared parameters that never ran: their values were not mapped onto
the servo's attributes, so the attributes stayed None (defect #3). The camera
velocity saturation also sat above the line that computes dq, so enabling it
would have raised on the first tick. They are now enabled (image_guards:=true),
and ibvs_node calls these after the gain schedule (feature) and after the final
dq (velocity).
"""
import numpy as np


def feature_guard_factor(u, v, width, height, margin_px, backoff):
    """(gain factor, margin_px_measured): back the gain off near the image edge.

    The feature at (u, v) is margin = min(u, w-u, v, h-v) pixels from the
    nearest edge; inside `margin_px` the gain is multiplied by `backoff`, so
    the servo slows as the fruit approaches the edge instead of pushing it out.
    """
    margin = float(min(u, width - u, v, height - v))
    return (backoff if margin < margin_px else 1.0), margin


def camera_velocity_scale(Js, dq, dt, v_max_px_s):
    """(scale <= 1, |image velocity| px/s) for the commanded joint step.

    Js: 3xN feature Jacobian (pixels per rad); dq: the step (rad) over dt (s).
    The image velocity of the feature centre is Js[:2] @ dq / dt; above
    v_max_px_s the whole step is scaled down to it.
    """
    if dt <= 1e-6:
        return 1.0, 0.0
    v = float(np.linalg.norm((np.asarray(Js) @ np.asarray(dq))[:2] / dt))
    return (min(1.0, v_max_px_s / v) if v > 0 else 1.0), v
