"""The observation vector, with a named layout.

WHY A NAMED LAYOUT AND NOT AN np.concatenate. An observation is an interface
between a training run and a checkpoint, and it is the interface most likely
to drift silently: append one field and every previously trained policy
becomes wrong in a way that produces plausible numbers rather than an
exception. `LAYOUT` below is the single declaration of that interface,
`observation_dim()` is derived from it, and `test_r5_observation_layout`
asserts the assembled vector matches it. A field added without updating
LAYOUT fails the test; a checkpoint from a different layout fails to load.

WHAT GOES IN, AND WHAT DELIBERATELY DOES NOT.

In: everything the base controller already computes (it is free), everything
the uncertainty estimator publishes (that is the project's own contribution
and the residual should be able to use it), the pose, the last command, and
the measured frame interval.

Not in: raw pixels. A CNN over 640x360 on a Xavier whose GPU is already
contended with Gazebo's camera rendering (the development notes) buys nothing here -- the
detector has already reduced the image to (u, v, r) plus a covariance, and
that reduction is the part of the pipeline this project actually validated.
A residual over a 44-vector trains in minutes on a CPU; a residual over an
image does not, and the sim-to-real gap of the pixels is the gap this
workspace has the least evidence about.

NaN IS NOT SILENTLY REPLACED. `c_heatmap` is NaN whenever no keypoint model
is loaded (D-12), and the message contract says NaN means "not measured" and
is never replaced by a neutral value. So it is not in the observation at all,
rather than entering as a zero that the network would read as "measured, and
low". Quantities that CAN be missing at runtime -- depth below the stereo
floor, a coasted detection -- enter as a value PLUS a validity bit, so the
network is told the difference instead of having to infer it.
"""

import numpy as np

# (name, dim, one-line meaning). The order here IS the observation order.
LAYOUT = [
    ("e_hat",          3, "feature error, normalised by half-image and r*"),
    ("e_norm",         1, "tanh(|e| / e_norm_scale_px)"),
    ("s_hat",          3, "measured features, centred and scaled"),
    ("depth",          3, "Z/scale, sigma_Z/scale, below-stereo-floor bit"),
    ("confidence",     4, "c, c_detector, c_depth, c_temporal (NOT c_heatmap)"),
    ("q_hat",          5, "joint pose, mapped into [-1,1] over LIMITS"),
    ("u_base_hat",     5, "base controller command / u_max"),
    ("u_prev_hat",     5, "command actually applied last frame / u_max"),
    ("conditioning",   2, "sigma_min/scale, log10(cond)/scale"),
    ("schedule",       2, "lambda_eff/lambda, normalised dt"),
    ("fsm",            5, "one-hot: SEARCH SERVO PREDICT RECOVER HALT"),
    ("goal_geometry",  3, "p*_cam: x/z, y/z, z/scale"),
    ("measurement",    2, "predicted bit, n_missed / miss_tolerance"),
    ("progress",       1, "step / max_steps"),
]

FSM_STATES = ["SEARCH", "SERVO", "PREDICT", "RECOVER", "HALT"]


def observation_dim():
    return sum(d for _n, d, _c in LAYOUT)


def field_slice(name):
    """The slice of the observation vector a named field occupies."""
    i = 0
    for n, d, _c in LAYOUT:
        if n == name:
            return slice(i, i + d)
        i += d
    raise KeyError(name)


def describe():
    """One line per field, for a results file header."""
    out = []
    i = 0
    for n, d, c in LAYOUT:
        out.append("%-14s [%2d:%2d]  %s" % (n, i, i + d, c))
        i += d
    return "\n".join(out)


class Normaliser(object):
    """Turns physical quantities into O(1) network inputs.

    Every scale comes from config/residual_rl.yaml `observation:`, and each
    one is a typical magnitude measured on this rig rather than a free knob.
    Changing one changes what the network sees, which is why the checkpoint
    carries the config hash.
    """

    def __init__(self, cfg, joint_limits):
        o = cfg["observation"]
        im = cfg["image"]
        self.width = float(im["width"])
        self.height = float(im["height"])
        self.cx = float(im["cx"])
        self.cy = float(im["cy"])
        self.e_r_floor = float(o["e_r_floor_px"])
        self.e_norm_scale = float(o["e_norm_scale_px"])
        self.radius_scale = float(o["radius_scale_px"])
        self.depth_scale = float(o["depth_scale_m"])
        self.sigma_z_scale = float(o["sigma_z_scale_m"])
        self.sigma_min_scale = float(o["sigma_min_scale"])
        self.cond_log10_scale = float(o["cond_log10_scale"])
        self.miss_tolerance = float(o["miss_tolerance"])
        self.stereo_floor = float(cfg["limits"]["stereo_floor_m"])
        self.u_max = float(cfg["limits"]["u_max_rad_s"])
        self.lam = float(cfg["base"]["ibvs"]["lambda_"])
        self.dt_lo, self.dt_hi = [float(x) for x in cfg["limits"]["dt_clamp_s"]]
        self.max_steps = float(cfg["episode"]["max_steps"])

        lim = np.asarray(joint_limits, float)
        self.q_mid = 0.5 * (lim[:, 0] + lim[:, 1])
        self.q_half = 0.5 * (lim[:, 1] - lim[:, 0])
        if np.any(self.q_half <= 0.0):
            raise ValueError("a joint limit has zero or negative width: %r"
                             % (lim,))

    def q(self, q):
        return np.clip((np.asarray(q, float) - self.q_mid) / self.q_half,
                       -1.5, 1.5)


def build(norm, base_cmd, s_meas, Z, sigma_z, confidence, q, u_prev, dt,
          fsm_state, p_star_cam, predicted, n_missed, step):
    """Assemble one observation. Returns float32, shape (observation_dim(),).

    `confidence` is (c, c_detector, c_depth, c_temporal). c_heatmap is NOT
    taken: it is NaN whenever no keypoint model is loaded, and the message
    contract forbids replacing a NaN with a neutral value.
    """
    q = np.asarray(q, float)
    s_meas = np.asarray(s_meas, float)
    s_star = np.asarray(base_cmd.s_star, float)
    e = np.asarray(base_cmd.e, float)

    r_star = max(float(s_star[2]), norm.e_r_floor)
    e_hat = np.array([e[0] / (0.5 * norm.width),
                      e[1] / (0.5 * norm.height),
                      e[2] / r_star])

    e_norm = np.array([np.tanh(float(np.linalg.norm(e)) / norm.e_norm_scale)])

    s_hat = np.array([(s_meas[0] - norm.cx) / (0.5 * norm.width),
                      (s_meas[1] - norm.cy) / (0.5 * norm.height),
                      s_meas[2] / norm.radius_scale])

    depth = np.array([Z / norm.depth_scale,
                      sigma_z / norm.sigma_z_scale,
                      1.0 if Z < norm.stereo_floor else 0.0])

    conf = np.asarray(confidence, float).reshape(4)

    q_hat = norm.q(q)

    u_base_hat = np.clip(np.asarray(base_cmd.u, float) / norm.u_max, -2.0, 2.0)
    u_prev_hat = np.clip(np.asarray(u_prev, float) / norm.u_max, -2.0, 2.0)

    cond = float(base_cmd.cond)
    cond = 1.0 if not np.isfinite(cond) or cond < 1.0 else cond
    conditioning = np.array([
        float(base_cmd.sigma_min) / norm.sigma_min_scale,
        np.log10(min(cond, 1.0e12)) / norm.cond_log10_scale])

    schedule = np.array([
        float(base_cmd.lambda_effective) / max(norm.lam, 1e-9),
        (float(dt) - norm.dt_lo) / max(norm.dt_hi - norm.dt_lo, 1e-9)])

    fsm = np.zeros(5)
    fsm[FSM_STATES.index(fsm_state)] = 1.0

    p = np.asarray(p_star_cam, float)
    pz = float(p[2]) if abs(float(p[2])) > 1e-6 else 1e-6
    goal_geometry = np.array([p[0] / pz, p[1] / pz, pz / norm.depth_scale])

    measurement = np.array([1.0 if predicted else 0.0,
                            float(n_missed) / max(norm.miss_tolerance, 1.0)])

    progress = np.array([float(step) / max(norm.max_steps, 1.0)])

    obs = np.concatenate([e_hat, e_norm, s_hat, depth, conf, q_hat,
                          u_base_hat, u_prev_hat, conditioning, schedule,
                          fsm, goal_geometry, measurement, progress])

    if obs.size != observation_dim():
        raise RuntimeError(
            "observation is %d long but LAYOUT declares %d. LAYOUT is the "
            "interface between a training run and a checkpoint; a field was "
            "added to build() without adding it to LAYOUT."
            % (obs.size, observation_dim()))
    return obs.astype(np.float32)
