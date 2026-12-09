#!/usr/bin/env python3
"""URDF-driven inverse kinematics for a serial revolute chain.

D-16, Option B, phase 3. Replaces the arm-specific closed form in
`potato_arm_kinematics.arm_kin` for arms that closed form does not describe.
NO GEOMETRY IS DECLARED HERE: the chain arrives as a `kinematics.SerialChain`
built from the robot description, so link lengths live in exactly one place.

WHAT THIS SOLVES, AND WHAT IT DOES NOT
======================================
`solve_position` drives the tip to a 3D POINT, not a full 6-DOF pose. That is
deliberate and it matches what the rig actually asks for: `arm_kin.ik` takes a
jaw position plus a tool PITCH, because a near-spherical fruit has no
meaningful yaw or roll about itself, and `vs_common`'s header records why the
"classical 6-DOF PBVS pose error" was rejected. Asking a 5-DOF arm for a
6-DOF pose would make the pseudo-inverse trade uncontrollable directions
against controllable ones and converge to a pose nobody requested.

REDUNDANCY RESOLUTION, STATED RATHER THAN IMPLIED
=================================================
A 3-row task on an n-joint arm leaves an (n-3)-dimensional null space: 2 for
the 5-DOF potato_arm, 3 for the 6-DOF stand-in. Left unresolved, the solver
wanders along it and parks wherever the iteration happens to stop -- typically
against a joint stop, because nothing pushes it away from one. Three terms
resolve it, applied in this order:

  1. DAMPED LEAST SQUARES (Levenberg-Marquardt) on the task itself.
     dq = J^T (J J^T + lambda^2 I)^-1 e. The damping is what makes a singular
     or near-singular J produce a small, bounded step instead of an enormous
     one. lambda is raised automatically near a singularity rather than being
     a fixed fudge -- see `_damping`.
  2. JOINT-LIMIT AVOIDANCE, projected into the null space. The gradient of a
     cost that grows as a joint approaches either stop is pushed through
     (I - J^+ J), so it steers the posture WITHOUT disturbing the task. This
     is the term whose absence produces the "converged, but two joints are
     saturated" failure `vs_common`'s header records from 2026-08-12.
  3. POSTURE BIAS toward `q_rest`, also null-space projected, so the arm
     prefers a repeatable configuration among the infinitely many that reach
     the same point. Without it, two runs from different starts reach the same
     fruit in visibly different postures and the executed paths are not
     comparable.

The result is CLAMPED into the joint limits at every iteration, so a returned
solution is always feasible; `solve_position` reports whether it also
converged, and by how much it missed if not.
"""
import numpy as np


class IKResult(object):
    """What the solver did, in enough detail to report rather than assert."""

    def __init__(self, q, ok, err_m, iters, reason, at_limit):
        self.q = q
        self.ok = bool(ok)
        self.err_m = float(err_m)
        self.iters = int(iters)
        self.reason = reason
        self.at_limit = list(at_limit)

    def __repr__(self):
        return ("IKResult(ok=%s, err=%.6f m, iters=%d, at_limit=%s, %r)"
                % (self.ok, self.err_m, self.iters, self.at_limit,
                   self.reason))


def joint_limits(chain, fallback=(-np.pi, np.pi)):
    """(n, 2) limits for the chain's movable joints.

    A continuous joint has no <limit> and comes back as the fallback, which is
    a full turn -- not a fabricated tighter bound. Callers that need a real
    bound should check `chain` rather than trust a default.
    """
    out = []
    for j in chain.movable:
        lo = fallback[0] if j.lower is None else float(j.lower)
        hi = fallback[1] if j.upper is None else float(j.upper)
        out.append((lo, hi))
    return np.array(out, dtype=float)


def _damping(J, lambda0, sigma_floor):
    """Levenberg-Marquardt damping, raised only where it is needed.

    Away from a singularity the damping is `lambda0`, small enough not to bias
    the step. As the smallest singular value falls below `sigma_floor` the
    damping grows smoothly, which trades exactness for a bounded step -- the
    standard Nakamura/Wampler remedy. Returning a fixed damping instead would
    either over-damp everywhere or blow up at the singularity.
    """
    s = np.linalg.svd(J, compute_uv=False)
    smin = float(s[-1]) if s.size else 0.0
    if smin >= sigma_floor:
        return lambda0, smin
    # grows to lambda0 + sigma_floor as smin -> 0
    return lambda0 + (1.0 - (smin / sigma_floor) ** 2) * sigma_floor, smin


def _limit_gradient(q, lim):
    """d/dq of a cost that rises as a joint nears either stop.

    Uses the classic mid-range cost, whose gradient is zero at the centre of
    travel and grows toward both stops. Joints with an infinite range
    contribute nothing rather than a NaN.
    """
    lo, hi = lim[:, 0], lim[:, 1]
    span = hi - lo
    good = np.isfinite(span) & (span > 1e-9)
    g = np.zeros_like(q)
    mid = np.where(good, (hi + lo) * 0.5, 0.0)
    g[good] = (q[good] - mid[good]) / (0.5 * span[good]) ** 2
    return g


def solve_position(chain, target_xyz, q0, q_rest=None, tol_m=1e-4,
                   max_iters=200, lambda0=0.01, sigma_floor=0.05,
                   step_clamp=0.2, w_limit=0.05, w_rest=0.01,
                   limit_margin=0.02):
    """Drive the chain tip to `target_xyz`. Returns an IKResult.

    q0        seed, normally the CURRENT joint vector -- seeding from the
              current posture is what keeps successive solutions continuous.
    q_rest    posture the null space is biased toward; defaults to q0, i.e.
              "stay near where you started".
    tol_m     convergence threshold on the position error.
    step_clamp  per-iteration cap on |dq|_inf, so one bad Jacobian cannot
              throw the arm across its workspace.
    limit_margin  solutions are reported `at_limit` within this many radians
              of a stop, so a caller can refuse a corner rather than discover
              it during execution.
    """
    lim = joint_limits(chain)
    q = np.clip(np.asarray(q0, dtype=float).copy(), lim[:, 0], lim[:, 1])
    q_rest = q.copy() if q_rest is None else np.asarray(q_rest, float).copy()
    target = np.asarray(target_xyz, dtype=float).reshape(3)

    err = np.inf
    smin = np.inf
    for it in range(1, max_iters + 1):
        p = chain.fk(q)[:3, 3]
        e = target - p
        err = float(np.linalg.norm(e))
        if err < tol_m:
            at = _at_limit(q, lim, limit_margin)
            return IKResult(q, True, err, it, "converged", at)

        J = chain.jacobian_base(q)[:3, :]          # position rows only
        lam, smin = _damping(J, lambda0, sigma_floor)
        JJt = J @ J.T + (lam ** 2) * np.eye(3)
        dq_task = J.T @ np.linalg.solve(JJt, e)

        # NULL-SPACE PROJECTOR FROM THE UNDAMPED PSEUDO-INVERSE, and that is
        # not a detail. Built from the DAMPED inverse (J^T (JJ^T + lam^2 I)^-1)
        # the matrix I - J^+ J is NOT a projector, so the secondary terms leak
        # into the task and the solver reaches an equilibrium where the
        # posture push exactly cancels the task pull. MEASURED 2026-08-23 with
        # w_limit=0.30: 32/120 targets converged, median final error 2.28e-04 m
        # -- stalled just above the 1e-4 tolerance, and unchanged at 800
        # iterations, which is what identified it as an equilibrium rather
        # than slow convergence. With the true projector and calibrated
        # weights the same 120 targets solve as reported in the phase-3 gate.
        N = np.eye(len(q)) - np.linalg.pinv(J) @ J
        dq_null = N @ (-w_limit * _limit_gradient(q, lim)
                       + w_rest * (q_rest - q))

        dq = dq_task + dq_null
        n = np.max(np.abs(dq)) if dq.size else 0.0
        if n > step_clamp:
            dq = dq * (step_clamp / n)
        q = np.clip(q + dq, lim[:, 0], lim[:, 1])

    at = _at_limit(q, lim, limit_margin)
    return IKResult(
        q, False, err, max_iters,
        "did not converge: %.6f m from target after %d iterations "
        "(sigma_min=%.4f). Reporting the miss rather than the closest guess."
        % (err, max_iters, smin), at)


def _at_limit(q, lim, margin):
    """Names-free list of indices sitting within `margin` of a stop."""
    out = []
    for i, (v, (lo, hi)) in enumerate(zip(q, lim)):
        if np.isfinite(lo) and v - lo <= margin:
            out.append(i)
        elif np.isfinite(hi) and hi - v <= margin:
            out.append(i)
    return out
