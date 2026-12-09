"""The model-based controller the residual corrects, behind one interface.

WHY AN INTERFACE AND NOT A FUNCTION. The residual is defined against
`u_base`, not against IBVS. Today `u_base` is the adaptive IBVS law, because
that is what exists and runs. After the Phase 4a acados go/no-go (D-14) it
becomes the NMPC. Both produce the same object -- a 5-vector of joint
velocities plus the diagnostics the observation and the reward need -- so
swapping them is a config flag, and the policy trained against one is at
least a warm start for the other.

WHAT THIS MODULE DOES NOT DO. It does not re-derive any math. `L_point`,
`L_radius`, `camera_jacobian`, `damped_pinv`, `manipulability`, `safe_step`
and `LIMITS` are all imported from `visual_servo_core.vs_common`, which is the
module the live IBVS node uses. Two bugs already shipped and were fixed in
that file -- the radius row of L was fully negated, and R_CAM_OPT was
transposed -- and both are invisible until the arm servos the fruit out of
frame. Re-deriving either here is how they come back.

The consequence is that this module cannot be imported without the workspace
on PYTHONPATH. That is deliberate: a version of the base controller that runs
without the rig's constants is a different controller.
"""

import numpy as np

from potato_arm_kinematics import arm_kin as ARM
from visual_servo_core import vs_common as V


class BaseCommand(object):
    """One frame of base-controller output, plus what the learner needs.

    `ok == False` means the base controller REFUSED to drive this frame, and
    the reason is in `reason` with its measured value and threshold. A refusal
    is not a zero command: the arm holds, and the residual is suppressed too
    (safety.project), because a residual added to a refusal would be the
    policy driving alone through a gate the model just declined.
    """

    __slots__ = ("u", "e", "s_star", "Z", "L", "Js", "sigma_min", "cond",
                 "w_manip", "lambda_nominal", "lambda_effective", "ok",
                 "reason", "p_star_cam")

    def __init__(self, u, e, s_star, Z, L, Js, sigma_min, cond, w_manip,
                 lambda_nominal, lambda_effective, ok, reason,
                 p_star_cam=None):
        self.u = u
        self.e = e
        self.s_star = s_star
        self.Z = Z
        self.L = L
        self.Js = Js
        self.sigma_min = sigma_min
        self.cond = cond
        self.w_manip = w_manip
        self.lambda_nominal = lambda_nominal
        self.lambda_effective = lambda_effective
        self.ok = ok
        self.reason = reason
        # The goal point in the optical frame. Carried on the command rather
        # than recomputed by the observation builder: rebuilding it costs a
        # forward kinematics call per frame, and two calls that are supposed
        # to agree are two chances to disagree.
        self.p_star_cam = (np.zeros(3) if p_star_cam is None
                           else np.asarray(p_star_cam, float))

    def __repr__(self):
        return ("BaseCommand(ok=%s, |e|=%.2f px, Z=%.3f m, sigma_min=%.2f, "
                "lam_eff=%.3f, reason=%r)"
                % (self.ok, float(np.linalg.norm(self.e)), self.Z,
                   self.sigma_min, self.lambda_effective, self.reason))


class BasePolicy(object):
    """u_base = policy.compute(...). Subclasses implement one method."""

    kind = "abstract"

    def compute(self, q, s_meas, Z, dt, K):
        raise NotImplementedError


class IbvsBasePolicy(BasePolicy):
    """The classical/adaptive IBVS law, at velocity level.

    This is `potato_arm_sim/scripts/ibvs_node.py`'s control law with the
    per-frame ROS plumbing (association, latching, debug images, settle
    counting) removed and `dt` factored out, so that it returns a JOINT
    VELOCITY rather than a joint step. The node computes

        dq = -lam_eff * (Jp @ e_ctrl) * dt  +  N @ dq_roll,
        dq_roll[4] = roll_gain * (grasp_roll - q5) * dt

    and every term carries the same `dt`, so dividing through gives

        u  = -lam_eff * (Jp @ e_ctrl)  +  N @ u_roll,
        u_roll[4] = roll_gain * (grasp_roll - q5)

    which is what this returns. The residual is defined at velocity level for
    the same reason the NMPC is (D-06): a step is a velocity times a frame
    interval that MOVES on this rig, from 0.12 s to 0.30 s measured, and a
    learner handed a step would have to learn the frame rate.

    THE GOAL IS NOT THE PRINCIPAL POINT. See DESIGN.md 3.2: the left eye sits
    CAM_EYE_Y (half the stereo baseline) off the centre line, so servoing the
    blob to (cx, cy) converges perfectly and grasps thin air beside the fruit
    -- measured with an earlier camera whose eye sat 0.060 m off centre, the
    jaw ended 0.0788 m away with 0.0778 m of it lateral. The goal features are
    rebuilt from `q` every frame as the pose from which the open-loop advance
    lands the jaw ON the fruit.
    """

    kind = "ibvs"

    def __init__(self, cfg):
        c = cfg["base"]["ibvs"]
        self.lam = float(c["lambda_"])
        self.damping = float(c["damping"])
        self.step_frac = float(c["step_frac"])
        self.advance = float(c["pregrasp_jaw_dist_m"])
        self.fruit_r_nominal = float(c["fruit_radius_m"])
        self.radius_bias_px = float(c["radius_bias_px"])
        self.roll_gain = float(c["roll_gain"])
        self.grasp_roll = float(c["grasp_roll_rad"])
        self.roll_feedforward = bool(c["roll_feedforward"])
        gl = c.get("gripper_len_m")
        self.gripper_len = (ARM.GRIPPER_LEN_DEFAULT if gl is None
                            else float(gl))
        self.sigma_threshold = float(cfg["limits"]["sigma_min_threshold"])

    # -- goal features ----------------------------------------------------
    def goal_features(self, q, K, cam_pose=None):
        """(s*, p*_cam, ok, reason). s* = (u*, v*, r*), rebuilt from q.

        `s*` moves with `q`, which is correct: the goal is defined relative to
        the gripper, not to the lens.
        """
        q = np.asarray(q, float)
        p_star = (ARM.jaw_position(q[:4], self.gripper_len)
                  + self.advance * ARM.tool_axis(q[:4]))
        R_opt, p_cam = V.camera_pose(q) if cam_pose is None else cam_pose
        p_star_cam = R_opt.T @ (p_star - p_cam)
        if p_star_cam[2] < 1e-3:
            return (np.zeros(3), p_star_cam, False,
                    "goal point behind the camera, p*_z=%.4f m < 1.0e-3 m"
                    % float(p_star_cam[2]))
        fx, fy = K[0, 0], K[1, 1]
        s_star = np.array([
            K[0, 2] + fx * p_star_cam[0] / p_star_cam[2],
            K[1, 2] + fy * p_star_cam[1] / p_star_cam[2],
            fx * self.fruit_r_nominal / p_star_cam[2]])
        return s_star, p_star_cam, True, "ok"

    # -- the law ----------------------------------------------------------
    def compute(self, q, s_meas, Z, dt, K, cam_pose=None):
        q = np.asarray(q, float)
        s_meas = np.asarray(s_meas, float)
        u_px, v_px, r_px = float(s_meas[0]), float(s_meas[1]), float(s_meas[2])

        s_star, p_star_cam, ok, reason = self.goal_features(q, K, cam_pose)
        if not ok:
            return BaseCommand(np.zeros(5), np.zeros(3), s_star, Z,
                               None, None, 0.0, float("inf"), 0.0,
                               self.lam, 0.0, False, reason, p_star_cam)

        e = s_meas - s_star

        L = np.vstack([V.interaction_matrix_point(u_px, v_px, Z, K),
                       V.interaction_matrix_area(u_px, v_px, Z, r_px, K)])
        J = V.camera_jacobian(q)
        Js = L @ J                                   # 3x5, pixels per rad

        # Step-size cap. Bounds the commanded image motion to step_frac of the
        # fruit's own apparent radius per FRAME, so the target cannot leave its
        # own neighbourhood at any range. It exists because a large error times
        # a fixed gain once drove the fruit clean off the frame in one step,
        # detections stopped, and the arm froze.
        e_norm = float(np.linalg.norm(e))
        lam_eff = self.lam
        if e_norm > 1e-6 and dt > 1e-6:
            lam_eff = min(self.lam, self.step_frac * r_px / (e_norm * dt))

        w_manip, sigma_min, cond = V.manipulability(Js)
        if sigma_min < self.sigma_threshold:
            return BaseCommand(
                np.zeros(5), e, s_star, Z, L, Js, sigma_min, cond, w_manip,
                self.lam, lam_eff, False,
                "NEAR-SINGULAR, sigma_min=%.2f < %.2f px/rad (cond=%.0f, "
                "w=%.3g) - holding pose" % (sigma_min, self.sigma_threshold,
                                            cond, w_manip),
                p_star_cam)

        # Feed the commanded roll forward out of the error: q5 is measured, so
        # the image motion its own roll will cause is known in advance and has
        # no business in a feedback term.
        e_ctrl = e.copy()
        roll_err = self.grasp_roll - q[4]
        if self.roll_feedforward and abs(roll_err) > 1e-4:
            dq5_ff = self.roll_gain * roll_err * dt
            duv = V.roll_image_disturbance(q, (u_px, v_px), Z, K, dq5_ff)
            e_ctrl[0] -= duv[0]
            e_ctrl[1] -= duv[1]

        Jp = V.damped_pinv(Js, self.damping)
        u = -lam_eff * (Jp @ e_ctrl)

        # Secondary task: the grasp roll, projected into the null space of the
        # image task so it can never disturb it. rank(N) = 2 here (3 features,
        # 5 joints).
        N = np.eye(5) - Jp @ Js
        u_roll = np.zeros(5)
        u_roll[4] = self.roll_gain * roll_err
        u = u + N @ u_roll

        return BaseCommand(u, e, s_star, Z, L, Js, sigma_min, cond, w_manip,
                           self.lam, lam_eff, True, "ok", p_star_cam)


class NmpcBasePolicy(BasePolicy):
    """The NMPC layer. Not implemented, and it does not pretend otherwise.

    `docs/ua_ibvs/DESIGN_DECISIONS.md` D-14: neither acados nor CasADi is
    installed on this machine and acados needs a source build on aarch64, so
    Phase 4a is a timeboxed spike with a written go/no-go that runs BEFORE any
    NMPC code. Until it passes there is no NMPC to wrap.

    This class exists so `base.kind: nmpc` is a config error with an
    explanation rather than an AttributeError three frames deep, and so the
    switch point is visible in the tree. It must never fall back to IBVS: a
    run labelled 'nmpc + residual' that silently produced 'ibvs + residual'
    would put a wrong row in the ablation table.
    """

    kind = "nmpc"

    def __init__(self, cfg):
        raise NotImplementedError(
            "base.kind = 'nmpc' but no NMPC exists in this workspace. "
            "docs/ua_ibvs/README.md phase table: Phase 4 is 'not started' and "
            "is gated on the Phase 4a acados build spike (D-14). Set "
            "base.kind: ibvs, or run the spike first. This does NOT fall back "
            "to IBVS on purpose -- a silent fallback would mislabel an "
            "ablation row.")


def make_base_policy(cfg):
    kind = cfg["base"]["kind"]
    if kind == "ibvs":
        return IbvsBasePolicy(cfg)
    if kind == "nmpc":
        return NmpcBasePolicy(cfg)
    raise ValueError("unknown base.kind %r" % (kind,))


def limits():
    """The joint limits, from the module that owns them.

    Elementwise tighter of arm_kin.JOINT_BOUNDS (the planner envelope) and the
    URDF <limit> tags (physical servo travel). They disagree in BOTH
    directions, so either alone lets the servo drive into a stop it did not
    know about. Read live rather than copied into the YAML, so a recalibration
    cannot leave a stale bound in a training config.
    """
    return np.asarray(V.LIMITS, float)
