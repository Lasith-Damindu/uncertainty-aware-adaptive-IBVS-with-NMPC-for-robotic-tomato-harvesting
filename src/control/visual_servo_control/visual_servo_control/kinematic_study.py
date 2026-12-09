"""C1 kinematic study, REBUILT from the report (user decision 2026-10-29; E1/E2).

The original C1 script is not in the workspace, its git history or ~/. This
rebuilds it from the report's Section VI-C description and must reproduce the
stored Tables XI / XII (Report_results/E1/C1_reference.md) before E1/E2 use it.

WHAT THE REPORT FIXES (VI-C): "a kinematic simulation built from the
workspace's own forward kinematics, camera Jacobian, interaction matrices,
damped inverse and safety step, with the live servo parameters and the camera
intrinsics. The fruit starts at the reference run's first target +-10 mm and
the arm at the home pose +-0.04 rad; frame intervals are drawn from the
measured 1/12-0.25 s span. Four laws: closed-loop hybrid, closed-loop IBVS
(radius range), open-loop look-then-move with stereo range and with
apparent-size range. Six conditions: nominal, image noise (1.5 px centroid,
1 px radius), small and large fruit (24.1 and 29.1 mm radius against the 27.35
mm prior), 5 mm/s drift, combined. 50 trials, common random numbers across
laws. Landing error = true fruit centre vs the point the open-loop advance
would reach. No dynamics, contact or occlusion; each joint setpoint is reached
within the frame interval."

EVERYTHING ELSE IS A CHOICE MADE HERE, named once in CHOICES, so a mismatch
with the stored tables points at a line, not at a guess. The law itself is the
node's: servo_law.gain (lambda schedule), vs_common interaction matrices,
camera_jacobian, damped_pinv, safe_step, and the hybrid's metric-to-pixel range
row (hybrid_node._range_feature). H1/H2/H3 arms use the node's own pure modules
(radius_hold, feedforward, gain_modes).
"""
import math

import numpy as np

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import cultivar
from visual_servo_core import vs_common as V
from visual_servo_control import feedforward as FF
from visual_servo_control import params as P
from visual_servo_control import radius_hold as RH
from visual_servo_control import servo_law

#: The reference run's first target, base_link, m (E0' / T2 seed-2 first pick,
#: target_base_m; Report_results/T0/baseline_T0.4.md).
TARGET0 = np.array([0.312, -0.011, 0.027])
#: grasp_sequencer_node home_q (4 joints) + wrist roll 0
HOME_Q = np.array([0.0, -2.0995, 2.7322, 1.3708, 0.0])

CHOICES = dict(
    # the detector's blob radius. "measured": r_blob = 1.011 r_geom - 0.945 px
    # (analytic_env, against Gazebo), the perception side adds 0.95 back;
    # "none": the blob radius is the geometric one (and nothing is added)
    silhouette="none",
    # depth: the camera spec's precision, sigma = k Z^2, k 0.02 /m (gemini305.yaml)
    depth_k_quad=0.02,
    # drift direction: "3d" = uniform on the sphere, the analytic env's draw
    # (the report gives the speed only); "horizontal" = in the ground plane
    drift_plane="3d",
    # open-loop look-then-move: one look at t=0, then either
    #   "frozen_servo": the same law servoing on that one measurement, frozen
    #                   (same step dynamics, no new images), or
    #   "joint_move":   a move to the goal pose at ltm_rate_rad_s
    #   "ik_timed":     the exact IK goal pose, landed after the time the
    #                   frozen servo needs to get there
    ltm_mode="ik_timed", ltm_rate_rad_s=0.8,
    # the C1-era law: image guards INERT (defect #3 was unfixed then)
    image_guards=False,
    timeout_s=30.0, settle_frames=6,
)

CONDITIONS = {
    "nominal": dict(noise=False, R=None, drift=0.0),
    "noise": dict(noise=True, R=None, drift=0.0),
    "small fruit": dict(noise=False, R=0.0241, drift=0.0),
    "large fruit": dict(noise=False, R=0.0291, drift=0.0),
    "drift 5 mm/s": dict(noise=False, R=None, drift=0.005),
    "combined": dict(noise=True, R=0.0241, drift=0.005),
}
LAWS = ("closed, hybrid", "closed, ibvs", "open, stereo", "open, radius")
#: E1 adds two arms (readiness Phase 6): IBVS with the held radius (H1) and
#: the hybrid with target-motion feed-forward (H2); extras factories below.
E1_ARMS = ("closed, ibvs + R_hat", "closed, hybrid + feed-forward")


def intrinsics():
    """K from the camera spec: fx = fy from the colour HFOV at the sim width."""
    cam = V.load_camera_spec()
    W, H = int(cam["sim"]["width"]), int(cam["sim"]["height"])
    f = 0.5 * W / math.tan(0.5 * math.radians(cam["color"]["hfov_deg"]))
    return np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]]), W, H


def live_params(**over):
    """The servo's declared defaults (params.SPEC) -- 'the live servo parameters'."""
    p = {n: P.SPEC[n][1] for n in ("lambda", "lambda_0", "lambda_inf", "lambda_dot_0",
                                   "lambda_adaptive", "damping", "step_frac", "pixel_tol",
                                   "radius_tol_px", "radius_bias_px", "pregrasp_jaw_dist_m",
                                   "max_joint_rate")}
    p["lambda"] = 3.0                     # the IBVS law's own default (ibvs_node)
    p["fruit_radius_m"] = cultivar.fruit_radius_m()
    p.update(over)
    return p


class Trial:
    """One trial's common random numbers (shared by every law of a condition)."""

    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.p0 = TARGET0 + r.uniform(-0.010, 0.010, 3)
        self.q0 = HOME_Q + r.uniform(-0.04, 0.04, 5)
        a = r.uniform(0.0, 2.0 * math.pi)
        d3 = r.normal(size=3)
        # CHOICES drift_plane
        self.drift_dir = (np.array([math.cos(a), math.sin(a), 0.0])
                          if CHOICES["drift_plane"] == "horizontal"
                          else d3 / np.linalg.norm(d3))
        self.dt = r.uniform(1.0 / 12.0, 0.25, 4000)
        self.n_px = r.normal(0.0, 1.0, (4000, 2))
        self.n_r = r.normal(0.0, 1.0, 4000)
        self.n_z = r.normal(0.0, 1.0, 4000)


def project(q, p, R, Km):
    R_opt, p_cam = V.camera_pose(q)
    c = R_opt.T @ (p - p_cam)
    Z = float(c[2])
    return np.array([Km[0, 2] + Km[0, 0] * c[0] / Z, Km[1, 2] + Km[1, 1] * c[1] / Z,
                     Km[0, 0] * R / Z]), Z


def measure(q, p, R, Km, cond, tr, k):
    """(u, v, r_px corrected as perception does, Z_centre with depth noise)."""
    s, Z = project(q, p, R, Km)
    if CHOICES["silhouette"] == "measured":
        r_blob = 1.011 * s[2] - 0.945 + P.SPEC["radius_bias_px"][1]
    else:
        r_blob = s[2]
    u, v = s[0], s[1]
    rn = 0.0
    if cond["noise"]:
        u += 1.5 * tr.n_px[k, 0]
        v += 1.5 * tr.n_px[k, 1]
        rn = 1.0 * tr.n_r[k]
    r = max(r_blob + rn, 1.0)
    Zd = Z + CHOICES["depth_k_quad"] * Z * Z * tr.n_z[k]
    return np.array([u, v, r]), Zd


def goal(q, prm, Km, R_use):
    p_star = K.jaw_position(q[:4]) + prm["pregrasp_jaw_dist_m"] * K.tool_axis(q[:4])
    s, Z = project(q, p_star, R_use, Km)
    return s, Z, p_star


def landing(q, p_fruit, prm):
    """(lateral, axial) m: fruit centre vs the point the open-loop advance reaches."""
    t = K.tool_axis(q[:4])
    reach = K.jaw_position(q[:4]) + prm["pregrasp_jaw_dist_m"] * t
    d = p_fruit - reach
    ax = float(d @ t)
    return float(np.linalg.norm(d - ax * t)), abs(ax)


def run_closed(law, cond, tr, Km, prm, extras=None, frozen=None):
    """One closed-loop trial. law: 'hybrid' | 'ibvs'. Returns a result dict.
    frozen: (p_est, R_est) -- servo on that one estimate instead of new images
    (the look-then-move arm, ltm_mode frozen_servo)."""
    extras = extras or {}
    R_true = cond["R"] or prm["fruit_radius_m"]
    q = tr.q0.copy()
    t, k, ok_count = 0.0, 0, 0
    e_hist, converged, t_conv = [], False, None
    rates = []
    dt_prev = None
    p_f = tr.p0.copy()
    while t < CHOICES["timeout_s"]:
        dt = float(tr.dt[k])
        p_f = tr.p0 + cond["drift"] * tr.drift_dir * t
        if frozen is None:
            s, Zd = measure(q, p_f, R_true, Km, cond, tr, k)
        else:
            s, Zd = project(q, frozen[0], frozen[1], Km)
        if "corrupt" in extras:
            # E2: an outlier burst replaces this frame's detection
            s = extras["corrupt"](s, t)
        if "radius" in extras:
            R_use = extras["radius"](s, Zd, R_true, Km)
        else:
            R_use = extras.get("R_use", prm["fruit_radius_m"])
        s_star, Z_star, _ = goal(q, prm, Km, R_use)
        Z_rad = Km[0, 0] * R_use / s[2]
        e = s - s_star
        if law == "hybrid":
            sc = -(s[2] / Zd)
            e[2] = sc * (Zd - Z_star)
            Lr = sc * np.array([[0.0, 0.0, -1.0,
                                 -(s[1] - Km[1, 2]) / Km[1, 1] * Zd,
                                 (s[0] - Km[0, 2]) / Km[0, 0] * Zd, 0.0]])
            Zp = Zd
        else:
            Lr = V.interaction_matrix_area(s[0], s[1], Z_rad, s[2], Km)
            Zp = Z_rad
        L = np.vstack([V.interaction_matrix_point(s[0], s[1], Zp, Km), Lr])
        Js = L @ V.camera_jacobian(q)
        en = float(np.linalg.norm(e))
        lam = servo_law.gain(en, dt, s[2], prm["lambda"], prm["lambda_0"], prm["lambda_inf"],
                             prm["lambda_dot_0"], prm["lambda_adaptive"], prm["step_frac"])
        if "gain" in extras:
            # E2: the gain under test (gain_modes.apply); None = hold this frame
            lam = extras["gain"](lam, s, Zd, Km, dt_prev, en, dt)
            if lam is None:
                rates.append(np.zeros_like(q))
                e_hist.append((t, s - s_star))
                ok_count = 0
                t += dt
                k += 1
                dt_prev = dt
                continue
        Jp = V.damped_pinv(Js, prm["damping"])
        ff = extras.get("ff")
        # the feed-forward's filter steps by the time since the LAST frame
        dq = -(Jp @ (lam * e + (ff(s, Js, dt_prev) if ff else 0.0))) * dt
        q_new, _, _ = V.safe_step(q, dq, prm["max_joint_rate"] * dt)
        if ff:
            extras["after"](Js, np.asarray(q_new) - q)
        rates.append((np.asarray(q_new, float) - q) / dt)
        q = np.asarray(q_new, float)
        dt_prev = dt
        e_hist.append((t, s - s_star))
        done = abs(e[0]) < prm["pixel_tol"] and abs(e[1]) < prm["pixel_tol"] and \
            abs((s - s_star)[2]) < prm["radius_tol_px"] if law == "ibvs" else \
            abs(e[0]) < prm["pixel_tol"] and abs(e[1]) < prm["pixel_tol"] and \
            abs(Zd - Z_star) * s[2] / Zd < prm["radius_tol_px"]
        ok_count = ok_count + 1 if done else 0
        t += dt
        k += 1
        if ok_count >= CHOICES["settle_frames"] and not converged:
            converged, t_conv = True, t
            break
    lat, ax = landing(q, tr.p0 + cond["drift"] * tr.drift_dir * t, prm)
    # H2's command spread, as the node's CommandSpread: per-joint SD of the
    # commanded rate over the approach; one number per trial = its 2-norm
    sd = np.std(np.vstack(rates), axis=0, ddof=1) if len(rates) >= 2 else None
    # H3's joint-rate step: per frame, the largest per-joint change of the
    # commanded rate from the previous frame (rad/s)
    steps = (np.max(np.abs(np.diff(np.vstack(rates), axis=0)), axis=1).tolist()
             if len(rates) >= 2 else [])
    return dict(converged=converged, t_conv=t_conv, lateral=lat, axial=ax,
                cmd_sd=None if sd is None else float(np.linalg.norm(sd)),
                R_used=R_use, rate_steps=steps, **response_metrics(e_hist))


def response_metrics(e_hist):
    """rise (90 % -> 10 % of the initial image error norm), overshoot (% of the
    initial error past zero along its direction), settle (last time outside
    10 %), steady-state |e| (median over the final second)."""
    ts = np.array([t for t, _ in e_hist])
    E = np.array([e[:2] for _, e in e_hist])
    n = np.linalg.norm(E, axis=1)
    if len(n) < 2 or n[0] < 1e-9:
        return dict(rise=None, overshoot=None, settle=None, ss=None)
    t90 = next((t for t, x in zip(ts, n) if x <= 0.9 * n[0]), None)
    t10 = next((t for t, x in zip(ts, n) if x <= 0.1 * n[0]), None)
    d0 = E[0] / n[0]
    over = max(0.0, float(-(E @ d0).min())) / n[0] * 100.0
    out = np.where(n > 0.1 * n[0])[0]
    settle = float(ts[out[-1]]) if len(out) else 0.0
    ss = float(np.median(n[ts >= ts[-1] - 1.0]))
    return dict(rise=None if t90 is None or t10 is None else t10 - t90,
                overshoot=over, settle=settle, ss=ss)


def run_open(range_src, cond, tr, Km, prm):
    """Look-then-move: one look at t=0, move to the goal pose, land."""
    R_true = cond["R"] or prm["fruit_radius_m"]
    q = tr.q0.copy()
    s, Zd = measure(q, tr.p0, R_true, Km, cond, tr, 0)
    Z = Zd if range_src == "stereo" else Km[0, 0] * prm["fruit_radius_m"] / s[2]
    R_opt, p_cam = V.camera_pose(q)
    ray = np.array([(s[0] - Km[0, 2]) / Km[0, 0], (s[1] - Km[1, 2]) / Km[1, 1], 1.0])
    p_est = p_cam + R_opt @ (ray * Z)
    if CHOICES["ltm_mode"] == "ik_timed":
        # the exact goal pose (IK below), reached after as long as the servo
        # would take to bring the believed fruit there
        R_est = prm["fruit_radius_m"] if range_src == "radius" else s[2] * Z / Km[0, 0]
        timed = run_closed("hybrid", dict(cond, noise=False), tr, Km, prm, frozen=(p_est, R_est))
        t_land = timed["t_conv"] if timed["t_conv"] is not None else CHOICES["timeout_s"]
    if CHOICES["ltm_mode"] == "frozen_servo":
        # the believed fruit: at p_est, of the radius its range source implies
        R_est = prm["fruit_radius_m"] if range_src == "radius" else s[2] * Z / Km[0, 0]
        res = run_closed("hybrid", dict(cond, noise=False), tr, Km, prm,
                         frozen=(p_est, R_est))
        res.update(rise=None, overshoot=None, settle=None, ss=None)
        return res
    # the goal pose: jaw + advance * tool axis = p_est at the current tool pitch
    sig = q[1] + q[2] + q[3]
    jaw = p_est.copy()
    q_goal = None
    for _ in range(6):
        q4, _info = K.ik(jaw, sig)
        if q4 is None:
            break
        q_goal = q4
        jaw = p_est - prm["pregrasp_jaw_dist_m"] * K.tool_axis(q4)
    if q_goal is None:
        return dict(converged=False, t_conv=None, lateral=None, axial=None,
                    rise=None, overshoot=None, settle=None, ss=None)
    t_move = (t_land if CHOICES["ltm_mode"] == "ik_timed"
              else float(np.max(np.abs(q_goal - q[:4]))) / CHOICES["ltm_rate_rad_s"])
    q_end = np.append(q_goal, q[4])
    lat, ax = landing(q_end, tr.p0 + cond["drift"] * tr.drift_dir * t_move, prm)
    return dict(converged=True, t_conv=t_move, lateral=lat, axial=ax,
                rise=None, overshoot=None, settle=None, ss=None)


def radius_hold_extras():
    """H1 arm: the node's RadiusHold, fed Eq. (19) from every frame's depth.

    The model's depth is the fruit CENTRE range with the spec's noise, so the
    surface range the node recovers (radius_hold.surface_range_from_centre_
    point) is that minus the true radius. The visibility tests always pass:
    the model has no occlusion or image border.
    """
    lo, hi = P.SPEC["fruit_radius_m"][3:5]
    rh = RH.RadiusHold(cultivar.fruit_radius_m(), P.SPEC["radius_hold_min_frames"][1], lo, hi)

    def radius(s, Zd, R_true, Km):
        rh.offer("target", RH.radius_from_depth(s[2], Zd - R_true, Km[0, 0]))
        return rh.radius()
    return {"radius": radius}


def feedforward_extras():
    """H2 arm: the node's TargetVelocity and feed-forward term, Eq. (20), with
    the node's KF tuning and min_hits. Camera motion = Js dq of the step the
    previous frame commanded (the model reaches each setpoint in its frame)."""
    tv = FF.TargetVelocity(P.SPEC["kf_meas_px"][1], P.SPEC["kf_accel_px_s2"][1])
    min_hits = P.SPEC["feedforward_min_hits"][1]
    st = {"cam": None}

    def ff(s, Js, dt_since_last):
        s_dot_t, hits = tv.update(s[0], s[1], dt_since_last or 0.0, st["cam"])
        st["cam"] = None
        if hits < min_hits:
            return np.zeros(Js.shape[0])
        return FF.feedforward_vector(s_dot_t, Js.shape[0])

    def after(Js, dq):
        st["cam"] = Js @ dq
    return {"ff": ff, "after": after}


#: law name -> (base law, extras factory)
ARM_EXTRAS = {"closed, ibvs + R_hat": ("closed, ibvs", radius_hold_extras),
              "closed, hybrid + feed-forward": ("closed, hybrid", feedforward_extras)}


def run_cell(cond_name, law, n=50, seed0=0, prm=None, extras_factory=None):
    Km, _, _ = intrinsics()
    prm = prm or live_params()
    cond = CONDITIONS[cond_name]
    if law in ARM_EXTRAS:
        law, extras_factory = ARM_EXTRAS[law]
    out = []
    for i in range(n):
        tr = Trial(seed0 + i)
        if law.startswith("closed"):
            ex = extras_factory() if extras_factory else None
            out.append(run_closed(law.split(", ")[1], cond, tr, Km, prm, ex))
        else:
            out.append(run_open(law.split(", ")[1], cond, tr, Km, prm))
    return out


def summarise(rows):
    import numpy as np
    def med(k):
        v = [r.get(k) for r in rows if r.get(k) is not None]
        return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))) \
            if v else (None, None, None)
    return dict(n=len(rows), conv=sum(r["converged"] for r in rows) / len(rows),
                lateral_mm=[None if x is None else 1e3 * x for x in med("lateral")],
                axial_mm=None if med("axial")[0] is None else 1e3 * med("axial")[0],
                rise_s=med("rise")[0], overshoot_pct=med("overshoot")[0],
                settle_s=med("settle")[0], ss_px=med("ss")[0], cmd_sd=med("cmd_sd")[0])
