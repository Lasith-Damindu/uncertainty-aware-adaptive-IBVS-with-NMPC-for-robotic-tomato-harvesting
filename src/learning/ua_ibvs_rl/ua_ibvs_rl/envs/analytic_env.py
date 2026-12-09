"""Fast analytic servo environment.

WHAT IT IS. A closed loop over the rig's own kinematics: the fruit is a sphere
at a point in `base_link`, the camera pose comes from
`vs_common.camera_pose(q)`, the projection is the pinhole model, and the arm
integrates the commanded joint velocity. Everything the controller consumes is
produced by the same functions the controller consumes it with, so the
environment cannot disagree with the controller about the interaction matrix
even in principle -- only about the WORLD.

WHAT IT IS NOT. It is not Gazebo. It has no contact, no fruit dynamics beyond
a scripted drift, no leaf occlusion geometry, no renderer, and its detector is
a noise model rather than HSV segmentation on a rendered image. Every one of
those is a way this environment can be wrong, and the design document lists
them as the R1 fidelity gate's job to bound.

WHAT IT MODELS ON PURPOSE, because these are the things the base controller is
known to get wrong on this rig and therefore the things a residual could
plausibly fix:

  * THE NOMINAL-SIZE ASSUMPTION. Range comes from Z = fx*R/r with R the
    NOMINAL fruit radius, but the true radius is randomised +-30%, so a fruit
    20% off nominal yields a range 20% off. This is H5's cost, and it is a
    systematic, state-dependent model error -- exactly the shape of error a
    residual can learn and a fixed gain cannot.

  * DEPTH THAT CAN VANISH. Stereo has a floor (limits.stereo_floor_m, the
    camera's operating minimum from gemini305.yaml) and gaps. Above the floor
    the estimate is fused; below it there is no stereo at all and the radius
    row of L is the only source of range. The switch is a discontinuity in the
    information the controller has. On the Gemini 305 the floor (0.04 m) lies
    below the ~0.155 m grasp standoff, so the env reaches it far less often
    than it did for the camera D-55 replaced.

  * A FRAME INTERVAL THAT MOVES. dt is sampled in [0.12, 0.30] s, the
    measured range on this rig. The step cap, lambda_eff and the integration
    all depend on it.

  * SILHOUETTE BIAS. Measured against Gazebo over 0.17-0.25 m:
    r_blob = 1.011*r_geometric - 0.945 px, residual 0.21 px. The perception
    side corrects it with a constant; the residue is a systematic radius
    error that biases RANGE.

  * DETECTION DROPOUT AND COASTING, which drive the FSM out of SERVO, where
    the residual is switched off by construction.

WHAT IS SYNTHETIC AND MUST BE RE-FITTED LATER. The confidence components
(c_detector, c_depth, c_temporal) are computed here from this environment's
OWN noise model, because the uncertainty estimator that will produce them for
real is Phase 1 and does not exist yet. They are therefore consistent, but
they are not measured. A policy pretrained against them has been trained on a
hypothesis about the uncertainty channel, and the design document records
that as a required re-fine-tune, not as a detail.
"""

import numpy as np

from potato_arm_kinematics import arm_kin as ARM
from visual_servo_core import vs_common as V

from .. import base_policy, config as cfgmod, features, reward as rewardmod, safety


class StepInfo(dict):
    """Plain dict; named for readability at call sites."""


class AnalyticServoEnv(object):
    """One episode = one approach to one fruit.

    Gym-ish API (reset -> obs; step(a) -> obs, reward, done, info) without a
    gym dependency: gymnasium is not installed here and installing it drags a
    resolver near torch, which the development notes forbids for good reason.
    """

    def __init__(self, cfg, seed=0, base=None):
        self.cfg = cfg
        self.rng = np.random.RandomState(seed)
        self.seed_value = seed

        self.base = base if base is not None else base_policy.make_base_policy(cfg)
        self.projector = safety.Projector(cfg)
        self.reward_fn = rewardmod.Reward(cfg)
        self.limits = base_policy.limits()
        self.norm = features.Normaliser(cfg, self.limits)
        self.K = cfgmod.image_matrix(cfg)

        ep = cfg["episode"]
        self.max_steps = int(ep["max_steps"])
        self.pixel_tol = float(ep["pixel_tol"])
        self.radius_tol = float(ep["radius_tol_px"])
        self.settle_ticks = int(ep["settle_ticks"])

        lim = cfg["limits"]
        self.stereo_floor = float(lim["stereo_floor_m"])
        self.latch_dist = float(lim["occlusion_latch_m"])
        self.fov_margin = float(lim["fov_margin_px"])

        self.rnd = cfg["randomise"]
        self.miss_tolerance = int(cfg["observation"]["miss_tolerance"])
        # T_lost, in frames: math_spec_defaults fsm.T_lost_s = 1.5 s at the
        # measured 6.07 Hz camera rate. Kept as frames because that is what
        # the episode counts.
        self.t_lost_frames = int(round(1.5 * 6.07))

        self.width = float(cfg["image"]["width"])
        self.height = float(cfg["image"]["height"])
        self.radius_bias_px = float(cfg["base"]["ibvs"]["radius_bias_px"])
        self.advance = float(cfg["base"]["ibvs"]["pregrasp_jaw_dist_m"])
        self.gripper_len = self.base.gripper_len

        self.observation_dim = features.observation_dim()
        self.action_dim = 5

        self._state = None
        self.reset()

    # ---------------------------------------------------------------- reset
    def seed(self, seed):
        self.rng = np.random.RandomState(seed)
        self.seed_value = seed

    def reset(self):
        r = self.rnd
        rng = self.rng

        for _attempt in range(64):
            box = r["fruit_xyz_m"]
            p_f = np.array([rng.uniform(*box["x"]),
                            rng.uniform(*box["y"]),
                            rng.uniform(*box["z"])])
            R_true = rng.uniform(*r["fruit_radius_m"])
            q0 = self._start_pose(p_f)
            if q0 is None:
                continue
            s, ok = self._render(q0, p_f, R_true)
            if ok:
                break
        else:
            # Never silently start from an unreachable scene: a "no visible
            # fruit" episode teaches the policy nothing and quietly changes
            # the distribution the results are quoted over.
            raise RuntimeError(
                "could not sample a start state with the fruit in view after "
                "64 attempts; randomise.fruit_xyz_m is outside the reachable, "
                "visible set for this rig")

        self._state = dict(
            q=q0,
            p_fruit=p_f,
            R_true=R_true,
            drift=self._sample_drift(),
            pixel_noise=rng.uniform(*r["pixel_noise_px"]),
            radius_noise=rng.uniform(*r["radius_noise_px"]),
            depth_sigma=rng.uniform(*r["depth_sigma_m"]),
            dropout=rng.uniform(*r["dropout_prob"]),
            u_prev=np.zeros(5),
            step=0,
            settle=0,
            n_missed=0,
            fsm="SERVO",
            last_s=None,
            last_Z=None,
            innovation=0.0,
            latched=False,
        )
        self._pending = self._observe(self._sample_dt())
        return self._pending[0]

    def _sample_dt(self):
        return float(self.rng.uniform(*self.rnd["dt_s"]))

    def _sample_drift(self):
        speed = self.rng.uniform(*self.rnd["fruit_drift_m_per_s"])
        d = self.rng.normal(size=3)
        n = np.linalg.norm(d)
        return (d / n) * speed if n > 1e-9 else np.zeros(3)

    def _start_pose(self, p_fruit):
        """A pose that looks at the fruit, jittered. None if IK fails.

        Starting from the analytic IK solution for a stand-off point and then
        jittering is what makes the fruit visible at t=0 without the episode
        being trivially converged: the jitter is 0.15 rad per joint, which at
        this arm's scale is tens of pixels of image error.
        """
        stand_off = float(self.rng.uniform(*self.rnd["start_standoff_m"]))
        direction = p_fruit / max(np.linalg.norm(p_fruit), 1e-9)
        target = p_fruit - stand_off * direction
        try:
            # ik_best_pitch returns (q4, info) and picks the achievable tool
            # pitch closest to straight down, refusing any pose whose servo
            # ticks would land outside the firmware's clamp window. A start
            # pose the firmware would silently clamp is not a start pose.
            sol, why = ARM.ik_best_pitch(target, self.gripper_len)
        except Exception:
            return None
        if sol is None:
            return None
        q = np.zeros(5)
        q[:4] = np.asarray(sol, float)[:4]
        q = q + self.rng.uniform(-1.0, 1.0, size=5) * float(
            self.rnd["q0_jitter_rad"])
        q = V.clamp_to_limits(q, 5)
        if V.cam_bar_hits_mount(q):
            return None
        return q

    # --------------------------------------------------------------- render
    def _render(self, q, p_fruit, R_true, cam_pose=None):
        """Geometric projection of the fruit. (s_geom, visible).

        `cam_pose` is threaded through everywhere it is already known.
        `V.camera_pose` runs a forward kinematics chain, and this environment
        used to call it three times per step for the same `q`.
        """
        R_opt, p_cam = V.camera_pose(q) if cam_pose is None else cam_pose
        p_f_cam = R_opt.T @ (np.asarray(p_fruit, float) - p_cam)
        Z = float(p_f_cam[2])
        if Z <= 1e-4:
            return np.zeros(3), False
        fx, fy = self.K[0, 0], self.K[1, 1]
        u = self.K[0, 2] + fx * p_f_cam[0] / Z
        v = self.K[1, 2] + fy * p_f_cam[1] / Z
        r = fx * R_true / Z
        vis = (0.0 <= u <= self.width) and (0.0 <= v <= self.height) and r > 0.5
        return np.array([u, v, r]), bool(vis)

    def _true_depth(self, q, p_fruit, cam_pose=None):
        R_opt, p_cam = V.camera_pose(q) if cam_pose is None else cam_pose
        return float((R_opt.T @ (np.asarray(p_fruit, float) - p_cam))[2])

    def _measure(self, st, dt, cam_pose):
        """Detector + depth model. Returns (s_meas, Z_hat, sigma_z, conf,
        predicted, visible)."""
        rng = self.rng
        s_geom, visible = self._render(st["q"], st["p_fruit"], st["R_true"],
                                       cam_pose)

        dropped = (not visible) or (rng.rand() < st["dropout"])
        if dropped:
            st["n_missed"] += 1
            if st["last_s"] is None:
                return None, None, None, None, True, visible
            # Coast on the last measurement. The real predictor propagates a
            # KF and inflates Sigma_s each step (D-04); here the inflation is
            # in sigma_z and c_temporal, and the feature is held.
            s_meas = np.asarray(st["last_s"], float).copy()
            Z_hat = float(st["last_Z"])
            sigma_z = st["depth_sigma"] * (1.0 + st["n_missed"])
            conf = self._confidence(st, sigma_z, held=True)
            return s_meas, Z_hat, sigma_z, conf, True, visible

        st["n_missed"] = 0

        # Silhouette bias, measured: r_blob = 1.011*r_geom - 0.945 px over
        # 0.17-0.25 m, residual 0.21 px. The perception side then adds
        # radius_bias_px back before anything consumes r.
        r_blob = 1.011 * s_geom[2] - 0.945
        s_meas = np.array([
            s_geom[0] + rng.normal(0.0, st["pixel_noise"]),
            s_geom[1] + rng.normal(0.0, st["pixel_noise"]),
            max(r_blob + rng.normal(0.0, st["radius_noise"])
                + self.radius_bias_px, 0.5)])

        Z_true = self._true_depth(st["q"], st["p_fruit"], cam_pose)

        # Range from the radius, with the NOMINAL radius. This is where the
        # size assumption costs: R_true is randomised, R_nominal is not.
        Z_radius = V.estimate_depth_from_radius(
            s_meas[2], self.K, self.base.fruit_r_nominal)
        sigma_radius = abs(Z_radius) * 0.15   # size spread, +-30% -> ~15% 1-sigma

        if Z_true >= self.stereo_floor:
            Z_stereo = Z_true + rng.normal(0.0, st["depth_sigma"])
            sigma_stereo = max(st["depth_sigma"], 1e-6)
            # Inverse-variance fusion of the two sources (z_source FUSED).
            w_s = 1.0 / (sigma_stereo ** 2)
            w_r = 1.0 / (sigma_radius ** 2 + 1e-12)
            Z_hat = (w_s * Z_stereo + w_r * Z_radius) / (w_s + w_r)
            sigma_z = float(np.sqrt(1.0 / (w_s + w_r)))
        else:
            # No stereo at all below the floor. z_source RADIUS.
            Z_hat = Z_radius
            sigma_z = sigma_radius

        if st["last_s"] is not None:
            st["innovation"] = float(np.linalg.norm(
                s_meas[:2] - np.asarray(st["last_s"], float)[:2]))

        conf = self._confidence(st, sigma_z, held=False)
        return s_meas, float(Z_hat), float(sigma_z), conf, False, visible

    def _confidence(self, st, sigma_z, held):
        """(c, c_detector, c_depth, c_temporal).

        SYNTHETIC. These are computed from this environment's own noise model,
        because the uncertainty estimator that will produce them for real is
        Phase 1 and does not exist yet. They are internally consistent and
        they are NOT measured; a policy pretrained against them must be
        re-fine-tuned once the real estimator exists. c_heatmap is absent
        rather than zero -- it is NaN whenever no keypoint model is loaded
        (D-12), and NaN is never replaced by a neutral value.
        """
        c_det = 0.0 if held else float(np.exp(-st["pixel_noise"] / 2.0))
        c_depth = float(np.exp(-sigma_z / 0.02))
        c_temporal = float(np.exp(-st["innovation"] / 20.0))
        c = float(np.clip((c_det + c_depth + c_temporal) / 3.0, 0.0, 1.0))
        return (c, c_det, c_depth, c_temporal)

    # -------------------------------------------------------------- observe
    def _observe(self, dt):
        """One perception frame: (obs, base_cmd, s_meas, Z, dt, measured).

        Called ONCE per control step and cached in `self._pending`, so the
        observation the learner acts on is the same frame the base controller
        acted on. Measuring twice per step would give the policy a different
        draw of detector noise from the one the base command was computed
        against -- the two would disagree about where the fruit is, and the
        residual would be learning to correct a measurement the base
        controller never saw.
        """
        st = self._state
        cam_pose = V.camera_pose(st["q"])
        s_meas, Z_hat, sigma_z, conf, predicted, _vis = self._measure(
            st, dt, cam_pose)

        if s_meas is None:
            # Nothing measured and nothing to coast on: SEARCH, and the base
            # controller has no input. The observation still has to exist, so
            # it is built around a refused base command rather than a
            # fabricated feature.
            st["fsm"] = "SEARCH"
            zero = base_policy.BaseCommand(
                np.zeros(5), np.zeros(3), np.zeros(3), 0.0, None, None,
                0.0, float("inf"), 0.0, self.base.lam, 0.0, False,
                "no detection and no track to coast on")
            obs = features.build(
                self.norm, zero, np.zeros(3), 0.0, 0.0, (0.0, 0.0, 0.0, 0.0),
                st["q"], st["u_prev"], dt, st["fsm"], np.array([0.0, 0.0, 1.0]),
                True, st["n_missed"], st["step"])
            return obs, zero, None, 0.0, dt, False

        st["fsm"] = self._fsm(st, predicted)
        base_cmd = self.base.compute(st["q"], s_meas, Z_hat, dt, self.K,
                                     cam_pose)

        obs = features.build(
            self.norm, base_cmd, s_meas, Z_hat, sigma_z, conf, st["q"],
            st["u_prev"], dt, st["fsm"], base_cmd.p_star_cam, predicted,
            st["n_missed"], st["step"])

        st["last_s"] = s_meas
        st["last_Z"] = Z_hat
        return obs, base_cmd, s_meas, Z_hat, dt, True

    def _fsm(self, st, predicted):
        """The subset of the DESIGN.md 3.6 FSM this environment can reach.

        SEARCH (nothing to track), SERVO, PREDICT (coasting), HALT (lost
        past T_lost). RECOVER is a retreat-to-last-good-pose behaviour that
        belongs to the control node, not to the plant, so it is not simulated
        -- and the residual is switched off in it anyway.
        """
        if st["n_missed"] > self.t_lost_frames:
            return "HALT"
        if predicted or st["n_missed"] > 0:
            return "PREDICT"
        return "SERVO"

    # ----------------------------------------------------------------- step
    def step(self, a, alpha=1.0):
        st = self._state
        obs, base_cmd, s_meas, _Z, dt, measured = self._pending

        u_total, q_new, u_res, a_clip, rep = self.projector.project(
            st["q"], base_cmd, a, alpha, dt, st["fsm"])

        # World update: the arm moves, and the fruit drifts.
        st["q"] = q_new
        st["p_fruit"] = st["p_fruit"] + st["drift"] * dt
        st["step"] += 1

        # ---- termination, on what the CONTROLLER can see.
        e = np.asarray(base_cmd.e, float)
        in_tol = (measured and base_cmd.ok
                  and abs(e[0]) < self.pixel_tol
                  and abs(e[1]) < self.pixel_tol
                  and abs(e[2]) < self.radius_tol)
        st["settle"] = st["settle"] + 1 if in_tol else 0
        converged = st["settle"] >= self.settle_ticks

        Z_true = self._true_depth(st["q"], st["p_fruit"])
        latched = (not st["latched"]) and Z_true < self.latch_dist
        if latched:
            st["latched"] = True

        # The FOV test is only meaningful when something was MEASURED. A
        # frame with no detection is a coasting frame, not a frame in which
        # the feature left the image, and scoring it as an FOV exit would
        # terminate the episode for a dropout the FSM is designed to survive.
        if measured:
            fov_px = safety.fov_violation_px(s_meas, self.K, self.width,
                                             self.height, self.fov_margin)
        else:
            fov_px = 0.0
        lost_frame = fov_px > self.fov_margin      # fully outside the margin
        halted = st["fsm"] == "HALT"
        timeout = st["step"] >= self.max_steps

        succeeded = bool(converged or latched)
        failed = bool(lost_frame or halted)
        done = bool(succeeded or failed or timeout)

        # ---- ground truth, for MEASUREMENT only. The learner never sees it,
        # and it is not in the reward: a reward that reads a channel hardware
        # does not have trains a policy that cannot be evaluated by the metric
        # it was trained on.
        p_star = (ARM.jaw_position(st["q"][:4], self.gripper_len)
                  + self.advance * ARM.tool_axis(st["q"][:4]))
        gt_jaw_error = float(np.linalg.norm(p_star - st["p_fruit"]))

        s_for_reward = s_meas if measured else base_cmd.s_star
        a_applied = self.projector.applied_action(u_res)
        info_r = self.reward_fn(base_cmd, a_applied, u_total, st["u_prev"],
                                s_for_reward, self.K, succeeded=succeeded,
                                failed=failed, gt_jaw_error_m=gt_jaw_error)

        st["u_prev"] = u_total
        self._pending = self._observe(self._sample_dt())

        info = StepInfo(
            reward=info_r.as_dict(),
            clamp=rep.as_dict(),
            dt=dt,
            measured=bool(measured),
            succeeded=succeeded,
            failed=failed,
            timeout=bool(timeout and not succeeded and not failed),
            converged=bool(converged),
            latched=bool(latched),
            lost_frame=bool(lost_frame),
            halted=bool(halted),
            gt_jaw_error_m=gt_jaw_error,
            e_norm=float(np.linalg.norm(e)),
            sigma_min=float(base_cmd.sigma_min),
            fov_px=float(fov_px),
            steps=int(st["step"]),
            u_residual_norm=float(np.linalg.norm(u_res)),
            # Both norms are reported. `a_norm` is what the POLICY emitted and
            # is what H13's saturation test reads; `a_applied_norm` is what
            # actually reached the arm after the alpha ramp and the
            # suppression gates. They differ, and conflating them would hide
            # a policy that saturates its bound whenever it is switched off.
            a_norm=float(np.linalg.norm(a_clip)),
            a_applied_norm=float(np.linalg.norm(a_applied)),
            base_ok=bool(base_cmd.ok),
            fsm=st["fsm"],
        )
        return self._pending[0], float(info_r.total), done, info

    # ------------------------------------------------------------- rollouts
    def rollout_base_only(self, max_steps=None):
        """One episode with the residual identically zero.

        This is the A0 arm, produced by the SAME code path as the residual
        arm, so a difference between the two cannot come from the harness.
        """
        self.reset()
        total = 0.0
        info = None
        n = max_steps or self.max_steps
        for _ in range(n):
            _obs, r, done, info = self.step(np.zeros(5), alpha=0.0)
            total += r
            if done:
                break
        return total, info


class VectorAnalyticEnv(object):
    """N independent environments, stepped in one call.

    A Python loop over N envs, not a batched array. The per-step cost here is
    dominated by forward kinematics, an SVD of a 3x5 and a 3x3 inverse -- all
    tiny, all in NumPy's C, and none of them shaped like something that
    vectorises across episodes without rewriting `vs_common`. Rewriting
    `vs_common` to be batched is exactly the "re-derive the math" move that
    put a negated L_radius row into this workspace once already.

    The measured throughput is reported by `scripts/train_residual.py --bench`
    rather than claimed here.
    """

    def __init__(self, cfg, n_envs, seed=0):
        base = base_policy.make_base_policy(cfg)     # stateless; shared
        self.envs = [AnalyticServoEnv(cfg, seed=seed + i, base=base)
                     for i in range(n_envs)]
        self.n = n_envs
        self.observation_dim = self.envs[0].observation_dim
        self.action_dim = self.envs[0].action_dim

    def reset(self):
        return np.stack([e.reset() for e in self.envs])

    def step(self, actions, alpha=1.0):
        obs, rews, dones, infos = [], [], [], []
        for env, a in zip(self.envs, actions):
            o, r, d, i = env.step(a, alpha=alpha)
            if d:
                o = env.reset()
            obs.append(o)
            rews.append(r)
            dones.append(d)
            infos.append(i)
        return (np.stack(obs), np.array(rews, dtype=np.float32),
                np.array(dones, dtype=bool), infos)
