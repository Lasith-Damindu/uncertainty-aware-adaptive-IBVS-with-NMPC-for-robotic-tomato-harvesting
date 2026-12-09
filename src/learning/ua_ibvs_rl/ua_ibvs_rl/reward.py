"""The reward, and why it is the NMPC stage cost.

DESIGN.md 3.5 states the objective the model-based layer optimises:

    min  sum_k [ ||s_k - s*||^2_Q  +  ||u_k||^2_R  +  ||du_k||^2_S ]
                                                    + ||s_N - s*||^2_QN

If the residual optimised a DIFFERENT objective, then any difference between
`base` and `base + residual` would confound two things -- a better optimiser
and a different goal -- and the ablation table would not be able to separate
them. So the per-step reward is the negated stage cost, with the same weights
(R = 1.0e-2, S = 1.0e-1, from math_spec_defaults.yaml), plus exactly three
terms the stage cost structurally cannot express:

  * the constraints, as penalties. The NMPC has them as soft constraints with
    slack; an RL agent has no constraint mechanism at all, so FOV margin and
    the singularity gate enter the reward. They are also the terms H12 is
    about, so they are logged separately, per episode, and never folded into
    a single scalar in a results table.

  * terminal success and failure. A finite-horizon stage cost has no notion
    of "the episode ended well"; a discounted return does, and the settle
    gate (six INDEPENDENT frames within tolerance) is the definition the live
    node already uses.

  * ||a_applied||^2, the residual magnitude. THIS IS THE TERM THAT MAKES IT
    RESIDUAL RL rather than RL with a warm start. It prices departure from
    the base controller, so the policy must earn every unit of correction it
    applies. Without it the policy drifts to whatever it likes inside the
    bound, the base controller stops explaining the trajectory, and H13's
    saturation test loses its meaning.

    APPLIED, not emitted: a_applied = u_residual / u_res_max, which is
    alpha*a while the residual is acting and exactly zero while it is
    suppressed (alpha = 0, or the FSM is not in SERVO, or the base refused).
    Pricing the raw policy output instead would make the alpha = 0 arm score
    differently from the base-only arm on identical trajectories -- the two
    would produce the same motion and different returns, and the A0 row of
    the ablation table would no longer be the baseline.

WHAT IS NOT IN THE REWARD. Nothing about the fruit's true position, and
nothing about the jaw's true distance to it. Both are available in simulation
and neither is available on hardware, and a reward that reads a ground-truth
channel trains a policy that cannot be evaluated by the metric it was trained
on. Ground truth is used for MEASUREMENT ONLY, in `RewardInfo.gt_*`, which the
evaluator reports and the learner never sees.
"""

import numpy as np

from . import safety


class RewardInfo(object):
    """Per-step breakdown. Every term is kept so a run can be re-scored.

    Re-scoring matters: `EXPERIMENTS.md` reserves the right to re-weight the
    confidence components offline without a re-run, and the same should be
    true of the reward. A scalar reward in a log is a number nobody can
    re-derive.
    """

    __slots__ = ("feature", "input", "input_rate", "residual", "fov",
                 "singular", "time", "terminal", "total",
                 "fov_px", "sigma_deficit", "gt_jaw_error_m")

    def __init__(self):
        for k in self.__slots__:
            setattr(self, k, 0.0)

    def as_dict(self):
        return dict((k, float(getattr(self, k))) for k in self.__slots__)


class Reward(object):
    def __init__(self, cfg):
        w = cfg["reward"]
        self.w_feature = float(w["w_feature"])
        self.w_input = float(w["w_input"])
        self.w_input_rate = float(w["w_input_rate"])
        self.w_residual = float(w["w_residual"])
        self.w_fov = float(w["w_fov"])
        self.w_singular = float(w["w_singular"])
        self.w_time = float(w["w_time"])
        self.r_success = float(w["r_success"])
        self.r_failure = float(w["r_failure"])

        self.u_max = float(cfg["limits"]["u_max_rad_s"])
        self.sigma_threshold = float(cfg["limits"]["sigma_min_threshold"])
        self.fov_margin = float(cfg["limits"]["fov_margin_px"])
        self.width = float(cfg["image"]["width"])
        self.height = float(cfg["image"]["height"])
        self.e_r_floor = float(cfg["observation"]["e_r_floor_px"])

    def __call__(self, base_cmd, a_applied, u_total, u_prev, s_meas, K,
                 succeeded=False, failed=False, gt_jaw_error_m=float("nan")):
        info = RewardInfo()

        # ---- ||s - s*||^2, normalised. The NMPC weights this by
        # Q_k = diag(Sigma_s)^-1 (D-02); here the normalisation is by image
        # size and r*, which is the same idea with a fixed rather than a
        # measured weight. Making Q_k uncertainty-weighted in the reward as
        # well is a SEPARATE ablation (A12) and is not folded in here, because
        # A11 vs A12 is what isolates it.
        e = np.asarray(base_cmd.e, float)
        r_star = max(float(base_cmd.s_star[2]), self.e_r_floor)
        e_hat = np.array([e[0] / (0.5 * self.width),
                          e[1] / (0.5 * self.height),
                          e[2] / r_star])
        info.feature = -self.w_feature * float(e_hat @ e_hat)

        u_hat = np.asarray(u_total, float) / self.u_max
        info.input = -self.w_input * float(u_hat @ u_hat)

        du_hat = (np.asarray(u_total, float) - np.asarray(u_prev, float)) / self.u_max
        info.input_rate = -self.w_input_rate * float(du_hat @ du_hat)

        a_applied = np.asarray(a_applied, float)
        info.residual = -self.w_residual * float(a_applied @ a_applied)

        fov_px = safety.fov_violation_px(s_meas, K, self.width, self.height,
                                         self.fov_margin)
        info.fov_px = fov_px
        info.fov = -self.w_fov * (fov_px / max(self.fov_margin, 1e-9))

        deficit = max(self.sigma_threshold - float(base_cmd.sigma_min), 0.0)
        info.sigma_deficit = deficit
        info.singular = -self.w_singular * (deficit / self.sigma_threshold)

        info.time = -self.w_time

        if succeeded:
            info.terminal += self.r_success
        if failed:
            info.terminal -= self.r_failure

        info.gt_jaw_error_m = float(gt_jaw_error_m)
        info.total = float(info.feature + info.input + info.input_rate
                           + info.residual + info.fov + info.singular
                           + info.time + info.terminal)
        return info
