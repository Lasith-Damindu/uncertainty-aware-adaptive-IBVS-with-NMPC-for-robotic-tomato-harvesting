"""Ripeness- and size-aware grasp force: policy and closed-loop controller.

ROS-FREE, so the unit tests, the bench sweep and any live node run the same
code. Fruit physics comes from ua_ibvs_sim.fruit_model; every tunable from
config/grasp_force.yaml via GraspConfig.

WHY FORCE (EFFORT) CONTROL. The arm's gripper runs a position controller,
which gz_ros2_control turns into a velocity servo capped by the joint effort
limit. Against a rigid fruit any position error drives that servo to the cap,
so in position mode the grip force IS the 6 N limit whatever is commanded --
there is nothing to regulate. A ripeness-dependent force needs the finger
commanded in force. This controller outputs per-finger EFFORT (N along the
joint, negative = closing, because both finger joints open towards +limit).

THE FORMULA (also fruit_model.required_grip_force):
    F_req = SF * m * (g + a_max) / (n_pads * mu)
Two opposed pads hold by friction; the worst case puts the whole load
m(g + a_max) tangential to the pads. F_ceiling = margin * the largest force
that keeps Hertz peak pressure below p_bruise AND force below F_crush.
If F_req > F_ceiling the grasp is UNSAFE at that acceleration. The policy then
lowers a_max to what the ceiling can hold, a_allowed = F_ceiling n mu / (SF m)
- g; if that is below accel_min it tries the next of cfg.fallback_strategies
and only then DECLINES. It never squeezes harder.

FALLBACKS ON THIS GRIPPER (Task 1b). slow: lower a_max (above). support: roll
the wrist (joint_6) by support_roll_deg about the tool axis so the jaw closes
at that angle to the horizontal; the lower pad then carries the weight in its
NORMAL direction instead of through friction (grasp_loads). Wider contact
(pad size) and more fingers are hardware: they are bench options
(fruit_bench pad_width_m / pad_material), never a planner fallback.
"""
import math
from dataclasses import dataclass, fields

import yaml

from ua_ibvs_sim import fruit_model as M

G = 9.80665


# ------------------------------------------------------------------- config
@dataclass
class GraspConfig:
    safety_factor: float = 1.5
    ceiling_margin: float = 0.8
    accel_nominal_mps2: float = 3.0
    accel_min_mps2: float = 0.5
    min_confidence: float = 0.7
    conservative_mode: str = "posterior_set"
    plausible_coverage: float = 0.99
    size_error_margin: float = 0.05
    close_force_n: float = 0.3
    contact_confirm_samples: int = 3
    stall_speed_mps: float = 0.002
    ramp_rate_n_per_s: float = 10.0
    settle_s: float = 0.2
    contact_lost_samples: int = 10
    slip_filter_alpha: float = 0.2
    slip_rate_threshold_mps: float = 0.005
    slip_confirm_samples: int = 3
    slip_step_n: float = 0.3
    slip_cooldown_samples: int = 10
    open_force_n: float = 1.0
    open_tolerance_m: float = 0.002
    release_timeout_s: float = 3.0
    close_timeout_s: float = 5.0
    fallback_strategies: tuple = ("slow",)
    support_roll_deg: float = 90.0
    neighbour_softer: bool = False
    neighbour_min_p2: float = 0.0

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise KeyError("grasp_force config has unknown keys %s" % unknown)
        def cast(k, v):
            t = type(getattr(cls, k))
            if t is bool and isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes")
            return t(v)
        return cls(**{k: cast(k, v) for k, v in d.items()})

    @classmethod
    def from_yaml(cls, path):
        with open(path) as fh:
            doc = yaml.safe_load(fh)
        return cls.from_dict(doc["/**"]["ros__parameters"]["grasp_force"])


# ------------------------------------------------------------------- policy
@dataclass
class GraspPlan:
    strategy: str          # nominal | slow | decline
    force_target_n: float
    force_ceiling_n: float
    force_required_n: float
    accel_mps2: float
    reason: str
    basis: str             # which fruit estimate the plan was made for
    roll_deg: float = 0.0  # wrist roll for the grasp: 0 side grasp, > 0 support


def conservative_estimate(table, est, stage_probs, conf, cfg):
    """The spec to plan against.

    Confident (conf >= min_confidence): the estimate as given. Otherwise the
    softest PLAUSIBLE stage (lowest damage thresholds) and the largest
    plausible mass, so the ceiling is the lowest and the required force the
    highest that the evidence allows.

    conservative_mode "posterior_set": plausible = the smallest set of stages
    holding `plausible_coverage` of the posterior; mass = the densest of them
    x the estimated volume x (1 + size_error_margin)^3.
    "any_probability" (the Phase 3 rule, kept for comparison): every stage
    with p > 0 and mass +20 %. MEASURED (fruit_check_v3_truss): QDA posteriors
    are never exactly 0, so that rule planned EVERY unsure fruit as red; 8 of
    20 declines were green/breaker/turning fruit the true spec holds.
    """
    order = list(M.STAGES)
    es = float(table["cultivars"][est.cultivar].get("E_scale", 1.0))
    if conf >= cfg.min_confidence or not stage_probs:
        top = sorted(stage_probs.items(), key=lambda kv: -kv[1])[:2] if stage_probs else []
        if not (cfg.neighbour_softer and len(top) == 2 and top[0][0] == est.stage
                and order.index(top[1][0]) == order.index(est.stage) + 1
                and top[1][1] >= cfg.neighbour_min_p2):
            return est, "estimate (%s, conf %.2f)" % (est.stage, conf)
        # Task 6: the runner-up is the next-riper stage. Ripeness is ordered, so
        # a confident miss is almost always one stage off; plan the SOFTER one.
        softer = top[1][0]
        rho = lambda s: float(table["ripeness_stages"][s]["rho"])  # noqa: E731
        mass = max(rho(est.stage), rho(softer)) * est.mass_kg / rho(est.stage)
        return _spec_for_stage(table, est, softer, mass, es), (
            "NEIGHBOUR-SOFTER: top-2 %s %.2f / %s %.2f are neighbours; planned for the "
            "riper %s" % (est.stage, top[0][1], softer, top[1][1], softer))
    if cfg.conservative_mode == "any_probability":
        stages = [s for s, p in stage_probs.items() if p > 0.0] or list(order)
        mass, how = est.mass_kg * 1.2, "mass +20%"
    elif cfg.conservative_mode == "posterior_set":
        stages, cum = [], 0.0
        for s, p in sorted(stage_probs.items(), key=lambda kv: -kv[1]):
            stages.append(s)
            cum += p
            if cum >= cfg.plausible_coverage:
                break
        rho = lambda s: float(table["ripeness_stages"][s]["rho"])  # noqa: E731
        vol = est.mass_kg / rho(est.stage)
        mass = max(rho(s) for s in stages) * vol * (1.0 + cfg.size_error_margin) ** 3
        how = ("stages %s cover %.0f%% of the posterior, mass = densest x volume x "
               "(1+%.2f)^3" % ("/".join(stages), 100 * cfg.plausible_coverage,
                               cfg.size_error_margin))
    else:
        raise ValueError("conservative_mode %r: use posterior_set or any_probability"
                         % cfg.conservative_mode)
    softest = max(stages, key=order.index)
    worst = _spec_for_stage(table, est, softest, mass, es)
    return worst, ("CONSERVATIVE: conf %.2f < %.2f, planned for softest plausible "
                   "stage %s; %s" % (conf, cfg.min_confidence, softest, how))


def _spec_for_stage(table, est, stage, mass, es):
    F_crush, p_bruise = M.damage_thresholds(table, est.cultivar, stage)
    rs = table["ripeness_stages"][stage]
    return M.FruitSpec(**dict(est.as_dict(), stage=stage, F_crush_N=F_crush,
                              p_bruise_Pa=p_bruise, nu=float(rs["nu"]),
                              E_Pa=float(rs["E_MPa"]) * es * 1e6, mass_kg=mass))


def grasp_loads(mass_kg, accel_mps2, roll_rad):
    """(tangential load T, extra normal load N on the lower pad), N, worst case
    over the lift (vertical a) and the transport (horizontal a along the pads).

    The jaw's closing axis is tilted roll_rad from the horizontal. Gravity
    splits into m g sin(roll) INTO the lower pad (no friction needed) and
    m g cos(roll) along the pads:
        lift:      T = m (g + a) cos(roll),        N = m (g + a) sin(roll)
        transport: T = m sqrt((g cos(roll))^2 + a^2),  N = m g sin(roll)
    roll = 0 gives T = m (g + a) and N = 0: exactly required_grip_force's load.
    Both pads carry T/2 each (no fruit rotation), so F_req = SF T / (2 mu)
    whatever the roll, and the lower pad's normal force is F + N."""
    c, s = math.cos(roll_rad), math.sin(roll_rad)
    T = mass_kg * max((G + accel_mps2) * c, math.hypot(G * c, accel_mps2))
    return T, mass_kg * (G + accel_mps2) * s


def _plan_support(spec, ceiling, cfg, a, basis):
    """Support grasp: largest a <= the requested one whose squeeze holds the
    tangential load while the lower pad (F + N) stays under the ceiling."""
    roll = math.radians(cfg.support_roll_deg)

    def need(acc):
        T, N = grasp_loads(spec.mass_kg, acc, roll)
        return max(cfg.safety_factor * T / (2.0 * spec.mu), cfg.close_force_n), N

    def ok(acc):
        F, N = need(acc)
        return F + N <= ceiling

    if ok(a):
        a_ok = a
    elif ok(cfg.accel_min_mps2):
        lo, hi = cfg.accel_min_mps2, a
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        a_ok = lo
    else:
        F, N = need(0.0)
        return None, ("support at roll %.0f deg: even at rest the lower pad needs F %.3f + "
                      "load %.3f N > ceiling %.3f N" % (cfg.support_roll_deg, F, N, ceiling))
    F, N = need(a_ok)
    return GraspPlan("support", F, ceiling - N, F, a_ok,
                     "support grasp, wrist roll %.0f deg: squeeze %.3f N + lower-pad load "
                     "%.3f N <= ceiling %.3f N at a=%.2f m/s^2"
                     % (cfg.support_roll_deg, F, N, ceiling, a_ok), basis,
                     cfg.support_roll_deg), ""


def plan_grasp(spec, pad_width_m, cfg, effort_limit_n, accel_mps2=None, basis="estimate",
               support_ok=False):
    """Decide target force and allowed acceleration for one fruit.
    support_ok: the caller can execute a support grasp for THIS fruit (the
    wrist can roll and the fruit spans the jaw's reach; fruit_bench decides)."""
    plan = _plan_side(spec, pad_width_m, cfg, effort_limit_n, accel_mps2, basis)
    if plan.strategy != "decline" or "support" not in cfg.fallback_strategies:
        return plan
    if not support_ok:
        plan.reason += "; support grasp not executable for this fruit here"
        return plan
    a = cfg.accel_nominal_mps2 if accel_mps2 is None else accel_mps2
    sup, why = _plan_support(spec, plan.force_ceiling_n, cfg, a, basis)
    if sup is None:
        plan.reason += "; " + why
        return plan
    return sup


def _plan_side(spec, pad_width_m, cfg, effort_limit_n, accel_mps2, basis):
    a = cfg.accel_nominal_mps2 if accel_mps2 is None else accel_mps2
    ceiling = min(M.force_ceiling(spec, pad_width_m, cfg.ceiling_margin), effort_limit_n)
    F_req = M.required_grip_force(spec.mass_kg, spec.mu, a, cfg.safety_factor)
    slow_ok = "slow" in cfg.fallback_strategies
    if F_req <= ceiling:
        target = max(F_req, cfg.close_force_n)
        return GraspPlan("nominal", min(target, ceiling), ceiling, F_req, a,
                         "F_req %.3f N <= ceiling %.3f N at a=%.2f m/s^2"
                         % (F_req, ceiling, a), basis)
    a_allowed = ceiling * 2.0 * spec.mu / (cfg.safety_factor * spec.mass_kg) - G
    if a_allowed < 0.0:
        F_static = M.required_grip_force(spec.mass_kg, spec.mu, 0.0, cfg.safety_factor)
        return GraspPlan("decline", 0.0, ceiling, F_req, 0.0,
                         "even holding still needs %.3f N > ceiling %.3f N (mu %.2f, "
                         "m %.1f g)"
                         % (F_static, ceiling, spec.mu, spec.mass_kg * 1e3), basis)
    if a_allowed >= cfg.accel_min_mps2 and slow_ok:
        return GraspPlan("slow", ceiling, ceiling,
                         M.required_grip_force(spec.mass_kg, spec.mu, a_allowed,
                                               cfg.safety_factor),
                         a_allowed,
                         "F_req %.3f N > ceiling %.3f N at a=%.2f; slowed to "
                         "a=%.2f m/s^2 (>= accel_min %.2f)"
                         % (F_req, ceiling, a, a_allowed, cfg.accel_min_mps2), basis)
    if not slow_ok:
        return GraspPlan("decline", 0.0, ceiling, F_req, a_allowed,
                         "F_req %.3f N > ceiling %.3f N at a=%.2f; slow fallback disabled"
                         % (F_req, ceiling, a), basis)
    return GraspPlan("decline", 0.0, ceiling, F_req, a_allowed,
                     "F_req %.3f N > ceiling %.3f N; even a=%.2f m/s^2 < accel_min "
                     "%.2f would not hold it"
                     % (F_req, ceiling, a_allowed, cfg.accel_min_mps2), basis)


# --------------------------------------------------------------- controller
@dataclass
class Obs:
    """One controller tick's inputs. Positions/velocities per finger joint
    (m, m/s; larger = more open). contact_*: that pad touches the target
    fruit. slip_rate: tangential fruit-to-pad speed, m/s, or None if unknown."""
    t: float
    pos_l: float
    pos_r: float
    vel_l: float
    vel_r: float
    contact_l: bool
    contact_r: bool
    slip_rate: float = None


class GraspController:
    """IDLE -> CLOSING -> SQUEEZE -> HOLD (<-> RETIGHTEN) -> RELEASING -> OPEN.
    Terminal faults: NO_CONTACT (closed fully or timed out without touching),
    DROPPED (contact lost while holding), SLIP_AT_CEILING (slipping with no
    force headroom left; the caller must slow down or set the fruit down)."""

    def __init__(self, cfg, open_pos_m, joint_friction_n=0.0):
        """joint_friction_n: the finger joint's Coulomb friction (URDF
        <dynamics friction>). The actuator must overcome it before any force
        reaches the pad, so it is ADDED to every closing effort and F_cmd is
        the force at the pad. MEASURED without it: pads squeezed 0.2 N under
        the planned force on every bench trial."""
        self.cfg = cfg
        self.open_pos = open_pos_m
        self.joint_friction = joint_friction_n
        self.state = "IDLE"
        self.F_cmd = 0.0
        self.plan = None
        self.log = []                  # (t, state, F_cmd, slip_f, note)
        self._reset_counters()

    def _reset_counters(self):
        self._both = 0
        self._stall = 0
        self._none = 0
        self._slip_f = 0.0
        self._slip_n = 0
        self._cool = 0
        self._t0 = None
        self._t_state = None
        self.slip_events = 0
        self.peak_cmd = 0.0

    def _to(self, t, state, note=""):
        self.state, self._t_state = state, t
        self.log.append((t, state, self.F_cmd, self._slip_f, note))

    def grasp(self, t, plan):
        if plan.strategy == "decline":
            raise ValueError("refusing to grasp a declined plan: " + plan.reason)
        self.plan = plan
        self._reset_counters()
        self._t0 = t
        self.F_cmd = self.cfg.close_force_n
        self._to(t, "CLOSING", plan.reason)

    def release(self, t):
        self._to(t, "RELEASING")

    def _efforts(self):
        if self.state in ("RELEASING", "OPEN", "IDLE"):
            f = self.cfg.open_force_n
            return f, f
        self.peak_cmd = max(self.peak_cmd, self.F_cmd)
        e = self.F_cmd + self.joint_friction
        return -e, -e

    def step(self, o):
        c = self.cfg
        s = self.state
        both = o.contact_l and o.contact_r
        if s == "CLOSING":
            self._both = self._both + 1 if both else 0
            stalled = max(abs(o.vel_l), abs(o.vel_r)) < c.stall_speed_mps and \
                o.t - self._t_state > 0.2
            self._stall = self._stall + 1 if stalled else 0
            if self._both >= c.contact_confirm_samples:
                self._to(o.t, "SQUEEZE", "contact on both pads")
            elif self._stall >= c.contact_confirm_samples and (o.contact_l or o.contact_r):
                self._to(o.t, "SQUEEZE", "stalled with one pad reporting contact")
            elif min(o.pos_l, o.pos_r) <= 1e-4:
                self._to(o.t, "NO_CONTACT", "closed fully (pos %.4f, %.4f m) without "
                         "contact" % (o.pos_l, o.pos_r))
            elif o.t - self._t0 > c.close_timeout_s:
                self._to(o.t, "NO_CONTACT", "no contact after %.2f s > close_timeout %.2f s"
                         % (o.t - self._t0, c.close_timeout_s))
        elif s == "SQUEEZE":
            self.F_cmd = min(self.plan.force_target_n,
                             c.close_force_n + c.ramp_rate_n_per_s * (o.t - self._t_state))
            if self.F_cmd >= self.plan.force_target_n and o.t - self._t_state >= \
                    (self.plan.force_target_n - c.close_force_n) / c.ramp_rate_n_per_s + c.settle_s:
                self._to(o.t, "HOLD", "at %.3f N" % self.F_cmd)
        elif s in ("HOLD", "RETIGHTEN", "SLIP_AT_CEILING"):
            self._none = self._none + 1 if not (o.contact_l or o.contact_r) else 0
            if self._none >= c.contact_lost_samples:
                self._to(o.t, "DROPPED", "no pad contact for %d samples" % self._none)
                return self._efforts()
            if o.slip_rate is not None:
                self._slip_f = (c.slip_filter_alpha * o.slip_rate
                                + (1.0 - c.slip_filter_alpha) * self._slip_f)
            if self._cool > 0:
                self._cool -= 1
            elif self._slip_f > c.slip_rate_threshold_mps:
                self._slip_n += 1
                if self._slip_n >= c.slip_confirm_samples:
                    self._slip_n = 0
                    self.slip_events += 1
                    if self.F_cmd + 1e-9 >= self.plan.force_ceiling_n:
                        if s != "SLIP_AT_CEILING":
                            self._to(o.t, "SLIP_AT_CEILING",
                                     "slip %.4f m/s > %.4f with force %.3f N at ceiling"
                                     % (self._slip_f, c.slip_rate_threshold_mps, self.F_cmd))
                    else:
                        self.F_cmd = min(self.plan.force_ceiling_n, self.F_cmd + c.slip_step_n)
                        self._cool = c.slip_cooldown_samples
                        self._to(o.t, "RETIGHTEN",
                                 "slip %.4f m/s > %.4f; force -> %.3f N (ceiling %.3f)"
                                 % (self._slip_f, c.slip_rate_threshold_mps, self.F_cmd,
                                    self.plan.force_ceiling_n))
            else:
                self._slip_n = 0
                if s == "RETIGHTEN" and self._cool == 0:
                    self._to(o.t, "HOLD", "slip settled at %.3f N" % self.F_cmd)
        elif s == "RELEASING":
            if min(o.pos_l, o.pos_r) >= self.open_pos - c.open_tolerance_m:
                self._to(o.t, "OPEN")
            elif o.t - self._t_state > c.release_timeout_s:
                self._to(o.t, "OPEN", "release timeout %.2f s; fingers at %.4f, %.4f m"
                         % (c.release_timeout_s, o.pos_l, o.pos_r))
        return self._efforts()

    @property
    def holding(self):
        return self.state in ("HOLD", "RETIGHTEN", "SLIP_AT_CEILING")


def profile_step(v, remaining_m, accel_mps2, vmax_mps, dt_nominal_s, dt_last_s=None,
                 max_step_ticks=2.0):
    """Next speed command (>= 0) of a rest-to-rest move, from the distance
    still to go. The speed may change by a * dt per CONTROL TICK, dt being the
    measured tick interval capped at max_step_ticks * dt_nominal, so a late
    tick never steps the speed by more than max_step_ticks nominal steps. The
    braking curve sqrt(2 a' d') uses the deceleration that cap actually allows
    at that interval, a' = a min(1, max_step_ticks dt_nominal / dt), and the
    distance left after one more tick at the current speed, d' = d - v dt.

    MEASURED (suite v3): the time-based profile recomputed v from elapsed sim
    time, so a tick 30-50 ms late (the 100 Hz loop ran at a median 60-70 Hz,
    p99 36-52 ms) stepped the carriage 0.14-0.40 m/s in one physics step.
    Trials with a step > 0.15 m/s failed 9 % of the time, those under 0.15 m/s
    0 %. At a = 6 m/s^2 the cap (2 ticks) is 0.12 m/s."""
    dt = max(dt_nominal_s, dt_last_s or dt_nominal_s)
    dt_step = min(dt, max_step_ticks * dt_nominal_s)
    a_eff = accel_mps2 * dt_step / dt
    d = max(0.0, remaining_m - v * dt)
    v_des = min(vmax_mps, math.sqrt(2.0 * a_eff * d))
    dv = accel_mps2 * dt_step
    return max(0.0, min(v + dv, max(v - dv, v_des)))


def accel_profile_time(distance_m, accel_mps2, vmax_mps):
    """Trapezoid duration for a rest-to-rest move; used to schedule bench legs."""
    d_acc = vmax_mps ** 2 / accel_mps2
    if distance_m <= d_acc:
        return 2.0 * math.sqrt(distance_m / accel_mps2)
    return 2.0 * vmax_mps / accel_mps2 + (distance_m - d_acc) / vmax_mps
