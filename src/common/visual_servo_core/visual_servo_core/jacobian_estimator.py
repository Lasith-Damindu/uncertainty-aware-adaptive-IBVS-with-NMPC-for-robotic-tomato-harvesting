"""Online estimation of the feature Jacobian for uncalibrated IBVS.

WHAT IS ESTIMATED. The servo law needs J = d e / d q, the 3x5 matrix that maps
a joint step (rad) to the change of the image error e = (e_u, e_v, e_range)
in pixels. The analytic version, J_an = L(s, Z) @ J_cam(q), is only as good as
the camera intrinsics, the hand-eye transform, the kinematic model and the
range Z = fx*R/r. Each of those is uncalibrated to some degree on a field
robot. This module corrects the analytic matrix online from what the image
actually did when the arm actually moved:

        J_hat(q, s) = J_an(q, s) + D

D is the learned calibration correction. Learning a correction rather than
the whole matrix keeps the part of J that is KNOWN to vary along an approach
(it scales with 1/Z and with the blob position) in the analytic model, so the
estimate does not have to re-learn it every frame. When J_an is constant the
update below is exactly the classical Broyden / RLS update of the full matrix.

Estimating d e / d q, and not d s / d q, is deliberate. The goal pixel s*(q)
moves with the arm (it is the projection of a point fixed to the jaw), so the
quantity the control law drives to zero changes by (ds - ds*) per step. The
measured error difference contains both terms. The analytic prior contains
only the first, and the correction learns the rest.

TWO UPDATE RULES, selected by `mode`. With J = J_an + D evaluated where the
step was taken, de the measured error change and dq the measured joint step:

  broyden   Rank-one secant update (Broyden, "good" form):
                D <- D + alpha * (de - J dq) dq^T / (dq^T dq + eps)
            normalised by the ACTUALLY APPLIED joint step dq, measured from
            joint_states, not by a commanded velocity times a nominal dt.
            Design decision D-03: the frame interval on the rig varies from
            0.17 s to 0.5 s, and normalising by v*dt would leak that factor of
            three into the learning rate.

  rls       Recursive least squares with exponential forgetting. All three
            rows share one regressor (dq), so they share one NxN covariance:
                k = P dq / (gamma + dq^T P dq)
                D <- D + (de - J dq) k^T
                P <- (P - k dq^T P) / gamma
            P is clipped to p_max so it cannot wind up while the arm is still.
            p0 sets how weak the initial prior is. Joint steps here are ~0.02
            rad, so dq^T P0 dq must be O(1) or larger for the first steps to
            count: measured in test_jacobian_estimator, p0 = 10 still leaves
            10 % of the calibration error after 300 steps, p0 = 1000 leaves
            0.1 %.

SAFETY. An update is SKIPPED, with the reason reported, when:
  - the applied step is too small to carry information (|dq| < delta_min);
  - the prediction error is implausibly large (|de - J dq| > innovation_max),
    which is what a target switch, a swaying truss or a bad detection looks
    like, not what a Jacobian error looks like;
  - the inputs are not finite.
After an update D is RESET to zero when the estimate has drifted more than
beta_reset (relative Frobenius norm, |D| / |J_an|) from the analytic matrix,
or the estimate has become singular (sigma_min < sigma_min_reset). Resets are
counted and reported, never silent.

No ROS imports: unit tested on its own in test/test_jacobian_estimator.py.
Defaults mirror ua_ibvs_control/config/math_spec_defaults.yaml ->
interaction_matrix.broyden / .rls.
"""
from dataclasses import dataclass

import numpy as np

MODES = ("none", "broyden", "rls")


@dataclass
class UpdateResult:
    """What one call to update() did. `reason` is human-readable and always set."""
    updated: bool
    reset: bool
    reason: str
    innovation: float = float("nan")   # |de - J dq| before the update, px
    step_norm: float = float("nan")    # |dq|, rad


class JacobianEstimator:
    """Online correction D of the analytic feature Jacobian: J_hat = J_an + D."""

    def __init__(self, mode="broyden", n_features=3, n_joints=5,
                 alpha=0.3, eps=1.0e-6, delta_min=1.0e-3, beta_reset=0.5,
                 gamma=0.99, p0=1.0e3, p_max=1.0e4,
                 innovation_max=40.0, sigma_min_reset=1.0e-3):
        if mode not in MODES:
            raise ValueError("jacobian estimator mode %r not in %s" % (mode, MODES))
        if not 0.0 < alpha <= 1.0:
            raise ValueError("broyden alpha must be in (0, 1], got %r" % alpha)
        if not 0.0 < gamma <= 1.0:
            raise ValueError("rls gamma must be in (0, 1], got %r" % gamma)
        self.mode = mode
        self.m, self.n = int(n_features), int(n_joints)
        self.alpha, self.eps = float(alpha), float(eps)
        self.delta_min, self.beta_reset = float(delta_min), float(beta_reset)
        self.gamma, self.p0, self.p_max = float(gamma), float(p0), float(p_max)
        self.innovation_max = float(innovation_max)
        self.sigma_min_reset = float(sigma_min_reset)

        self.D = np.zeros((self.m, self.n))     # learned correction
        self.P = np.eye(self.n) * self.p0       # RLS covariance
        self.n_updates = 0
        self.n_skipped = 0
        self.n_resets = 0
        self.last_reset_reason = None

    # ------------------------------------------------------------------ state
    @property
    def enabled(self):
        return self.mode != "none"

    def reset(self, why="reset"):
        """Forget the learned correction. Returns the reason, for logging."""
        if np.any(self.D) or self.n_updates:
            self.n_resets += 1
        self.D = np.zeros((self.m, self.n))
        self.P = np.eye(self.n) * self.p0
        self.last_reset_reason = why
        return why

    def estimate(self, J_an):
        """The Jacobian the control law should use at the current frame."""
        J_an = np.asarray(J_an, dtype=float)
        if J_an.shape != (self.m, self.n):
            raise ValueError("analytic Jacobian has shape %s, expected (%d, %d)"
                             % (J_an.shape, self.m, self.n))
        return J_an if not self.enabled else J_an + self.D

    def relative_drift(self, J_an):
        """|D|_F / |J_an|_F, the quantity the reset is tested on."""
        return float(np.linalg.norm(self.D)
                     / max(np.linalg.norm(np.asarray(J_an, dtype=float)), 1e-12))

    # ----------------------------------------------------------------- update
    def update(self, de, dq, J_an):
        """One secant / RLS step.

        de    measured change of the error vector between two frames (px)
        dq    measured joint step between the same two frames (rad)
        J_an  analytic Jacobian at the frame where the step was taken
        """
        if not self.enabled:
            return UpdateResult(False, False, "estimator disabled")
        de = np.asarray(de, dtype=float).reshape(self.m)
        dq = np.asarray(dq, dtype=float).reshape(self.n)
        J_an = np.asarray(J_an, dtype=float).reshape(self.m, self.n)
        if not (np.all(np.isfinite(de)) and np.all(np.isfinite(dq))
                and np.all(np.isfinite(J_an))):
            self.n_skipped += 1
            return UpdateResult(False, False, "non-finite input")

        J = J_an + self.D
        step = float(np.linalg.norm(dq))
        resid = de - J @ dq
        innov = float(np.linalg.norm(resid))
        if step < self.delta_min:
            self.n_skipped += 1
            return UpdateResult(False, False,
                                "step |dq|=%.2e < delta_min=%.2e" % (step, self.delta_min),
                                innov, step)
        if innov > self.innovation_max:
            self.n_skipped += 1
            return UpdateResult(False, False,
                                "innovation %.1f px > %.1f px (target motion or "
                                "bad detection, not a Jacobian error)"
                                % (innov, self.innovation_max), innov, step)

        if self.mode == "broyden":
            self.D = self.D + self.alpha * np.outer(resid, dq) / (dq @ dq + self.eps)
        else:  # rls
            Pdq = self.P @ dq
            k = Pdq / (self.gamma + dq @ Pdq)
            self.D = self.D + np.outer(resid, k)
            self.P = (self.P - np.outer(k, Pdq)) / self.gamma
            self.P = 0.5 * (self.P + self.P.T)           # keep symmetric
            pmax = float(np.max(np.diag(self.P)))
            if pmax > self.p_max:                         # anti wind-up
                self.P *= self.p_max / pmax
        self.n_updates += 1

        drift = self.relative_drift(J_an)
        sigma_min = float(np.linalg.svd(J_an + self.D, compute_uv=False)[-1])
        if drift > self.beta_reset:
            why = ("drift %.2f > beta_reset %.2f from the analytic matrix"
                   % (drift, self.beta_reset))
            self.reset(why)
            return UpdateResult(True, True, why, innov, step)
        if sigma_min < self.sigma_min_reset:
            why = ("estimate singular, sigma_min %.2e < %.2e"
                   % (sigma_min, self.sigma_min_reset))
            self.reset(why)
            return UpdateResult(True, True, why, innov, step)
        return UpdateResult(True, False, "updated (drift %.2f)" % drift, innov, step)

    def summary(self):
        return ("mode=%s updates=%d skipped=%d resets=%d |D|=%.1f"
                % (self.mode, self.n_updates, self.n_skipped, self.n_resets,
                   float(np.linalg.norm(self.D))))
