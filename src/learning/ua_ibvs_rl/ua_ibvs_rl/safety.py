"""The projection between the policy and the arm.

THIS IS THE ARGUMENT FOR RUNNING A LEARNED POLICY ON THIS RIG AT ALL.

The policy emits `a` in [-1,1]^5 and nothing else. It does not choose the
scale, it does not choose whether it is allowed to act, and it never sees the
command that reaches the arm. Everything that decides whether a command is
safe runs HERE, after the residual has been added to the base command:

    a          -> clipped to [-1,1]                       (the box the actor's
                                                           tanh already gives,
                                                           re-imposed because a
                                                           loaded checkpoint is
                                                           not proof of one)
    u_res      =  alpha * u_res_max * a
    u_total    =  u_base + u_res
    |u_total|  <= u_max, by UNIFORM scaling               (not per-joint clip:
                                                           clipping one joint
                                                           rotates the whole
                                                           command in image
                                                           space, which is a
                                                           different command,
                                                           not a smaller one)
    q_new      =  safe_step(q, u_total*dt, u_max*dt)      (joint limits, and
                                                           the camera-bar vs
                                                           pedestal keep-out)

and two suppressions that are about authority rather than magnitude:

    FSM not SERVO      -> u_res := 0. PREDICT coasts on a propagated feature,
                          RECOVER retreats to a last-good pose, HALT commands
                          zero and latches. None of those are states whose
                          behaviour a reward function was fitted to, and HALT
                          is the safety case for the hardware phase. The
                          residual has nothing to say there.
    base refused       -> u_total := 0, q_new := q. If the model-based layer
                          declined to drive (near-singular, goal behind the
                          camera), the residual does not get to drive alone
                          through the gate the model just closed.

Every gate that fires is recorded with the MEASURED value and the THRESHOLD it
was compared against, per the workspace logging convention, and the report is
published on ResidualState. "clamped" on its own would tell a reviewer that
the projection fired but not by how much, and by how much IS the evidence for
H12 and H13.
"""

import numpy as np

from visual_servo_core import vs_common as V

SERVO = "SERVO"


class ClampReport(object):
    """Which gates fired this frame, with the numbers that made them fire.

    Reasons ACCUMULATE. More than one gate can fire on the same frame -- the
    FSM can suppress the residual while the base command itself is over the
    rate ceiling -- and a single overwritten string would report whichever one
    happened to run last. `reason` joins every reason in the order they fired,
    so the ResidualState line names all of them.
    """

    FIELDS = ("clamped_rate", "clamp_rate_worst", "clamp_rate_limit",
              "clamped_limit", "refused_collision", "zeroed_fsm",
              "zeroed_singular", "zeroed_base_refused", "sigma_min",
              "sigma_threshold", "reason")

    __slots__ = ("clamped_rate", "clamp_rate_worst", "clamp_rate_limit",
                 "clamped_limit", "refused_collision", "zeroed_fsm",
                 "zeroed_singular", "zeroed_base_refused", "sigma_min",
                 "sigma_threshold", "_reasons")

    def __init__(self):
        self.clamped_rate = False
        self.clamp_rate_worst = 0.0
        self.clamp_rate_limit = 0.0
        self.clamped_limit = False
        self.refused_collision = False
        self.zeroed_fsm = False
        self.zeroed_singular = False
        self.zeroed_base_refused = False
        self.sigma_min = 0.0
        self.sigma_threshold = 0.0
        self._reasons = []

    def note(self, text):
        self._reasons.append(text)

    @property
    def reason(self):
        return "; ".join(self._reasons) if self._reasons else "ok"

    @property
    def residual_suppressed(self):
        return (self.zeroed_fsm or self.zeroed_singular
                or self.zeroed_base_refused)

    @property
    def any_clamp(self):
        return (self.clamped_rate or self.clamped_limit
                or self.refused_collision or self.residual_suppressed)

    def as_dict(self):
        return dict((k, getattr(self, k)) for k in self.FIELDS)

    def __repr__(self):
        return "ClampReport(%s)" % self.reason


class Projector(object):
    """Holds the bounds so they are read from config exactly once."""

    def __init__(self, cfg):
        lim = cfg["limits"]
        res = cfg["residual"]
        self.u_max = float(lim["u_max_rad_s"])
        self.sigma_threshold = float(lim["sigma_min_threshold"])
        self.dt_lo, self.dt_hi = [float(x) for x in lim["dt_clamp_s"]]
        self.u_res_max = float(res["u_res_frac"]) * self.u_max
        self.zero_outside_servo = bool(res["zero_outside_servo"])

    # -- dt ---------------------------------------------------------------
    def clamp_dt(self, dt):
        """dt is MEASURED, never 1/rate_hz, and always clamped.

        DESIGN.md 6.1: this rig has already been burned once. The IBVS law ran
        at 20 Hz while the camera rendered at 4-6 Hz, so one measurement drove
        three to five commands and the loop integrated its own stale data --
        measured, one frame was reused for eleven ticks while base_y swung
        -2.096 -> -0.971 rad and the fruit left the frame. A control loop
        whose stability depends on how many other nodes are running is not
        stable, it is lucky.
        """
        return float(min(max(float(dt), self.dt_lo), self.dt_hi))

    # -- the projection ---------------------------------------------------
    def applied_action(self, u_res):
        """The residual expressed back in action units, in [-1, 1]^5.

        `u_res / u_res_max` = alpha*a while the residual is acting, and
        exactly zero while it is suppressed. This is the quantity the reward
        prices, so that an arm whose residual did nothing scores exactly like
        the base arm on the same trajectory.
        """
        return np.asarray(u_res, float) / self.u_res_max

    def project(self, q, base_cmd, a, alpha, dt, fsm_state=SERVO):
        """(u_total, q_new, u_residual, a_clipped, report).

        `base_cmd` is a base_policy.BaseCommand. `a` is the raw policy output.
        `alpha` is the residual scale in force this frame (0 at the start of a
        ramp, `alpha_deploy` at inference).
        """
        q = np.asarray(q, float)
        rep = ClampReport()
        rep.sigma_min = float(base_cmd.sigma_min)
        rep.sigma_threshold = self.sigma_threshold
        rep.clamp_rate_limit = self.u_max
        dt = self.clamp_dt(dt)

        a = np.clip(np.asarray(a, float).reshape(5), -1.0, 1.0)

        # ---- authority gates: does the residual act at all this frame?
        act = True
        if self.zero_outside_servo and fsm_state != SERVO:
            act = False
            rep.zeroed_fsm = True
            rep.note("residual zeroed: fsm=%s != %s" % (fsm_state, SERVO))
        if not base_cmd.ok:
            act = False
            rep.zeroed_base_refused = True
            if base_cmd.sigma_min < self.sigma_threshold:
                rep.zeroed_singular = True
            rep.note("residual zeroed and command held: base refused (%s)"
                     % base_cmd.reason)

        u_res = (alpha * self.u_res_max * a) if act else np.zeros(5)

        # A base refusal means HOLD, not "command zero velocity and hope":
        # the live node publishes nothing and the arm stays where it is.
        if not base_cmd.ok:
            return np.zeros(5), q.copy(), u_res, a, rep

        u_total = np.asarray(base_cmd.u, float) + u_res

        # ---- rate ceiling, by uniform scaling
        worst = float(np.max(np.abs(u_total))) if u_total.size else 0.0
        rep.clamp_rate_worst = worst
        if worst > self.u_max:
            u_total = u_total * (self.u_max / worst)
            rep.clamped_rate = True
            rep.note("rate clamped: max|u|=%.4f > u_max=%.4f rad/s "
                     "(scaled by %.3f)"
                     % (worst, self.u_max, self.u_max / worst))

        # ---- joint limits and the pedestal keep-out, from the module that
        # owns them. safe_step caps the per-tick step, clamps into LIMITS and
        # refuses a step that would drive the camera bar into the pedestal.
        dq = u_total * dt
        q_new, ok, why = V.safe_step(q, dq, self.u_max * dt)
        if not ok:
            rep.refused_collision = True
            rep.note("step refused (%s)" % why)
            return np.zeros(5), q.copy(), u_res, a, rep

        # Did the limit clamp bite? Compare what safe_step produced against
        # what the unclamped integration would have produced.
        q_free = q + dq
        if not np.allclose(q_new, q_free, atol=1e-12):
            rep.clamped_limit = True
            lim = np.asarray(V.LIMITS, float)
            j = int(np.argmax(np.abs(q_new - q_free)))
            rep.note("joint limit clamped: q[%d] %+.4f -> %+.4f rad "
                     "(bounds %+.4f .. %+.4f)"
                     % (j, q_free[j], q_new[j], lim[j, 0], lim[j, 1]))
            # The applied velocity is what actually happened, not what was
            # asked for. Feeding the ASKED-for command back into the input-rate
            # penalty would price a motion the arm never made.
            u_total = (q_new - q) / dt

        return u_total, q_new, u_res, a, rep


def fov_violation_px(s, K, width, height, margin_px):
    """How far outside the safe image box the feature is, in pixels.

    Zero inside. Positive and growing outside, so it is usable both as a
    reward term and as a termination test. The margin keeps the feature off
    the literal edge, where a blob is clipped and its radius -- and therefore
    the range estimate Z = fx*R/r -- reads FURTHER AWAY exactly when the arm
    should be stopping.
    """
    u, v = float(s[0]), float(s[1])
    du = max(margin_px - u, u - (width - margin_px), 0.0)
    dv = max(margin_px - v, v - (height - margin_px), 0.0)
    return float(np.hypot(du, dv))
