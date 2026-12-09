"""Projection, the interaction matrix, and the feature-to-joint map.

MATH_SPEC Part 1 and Part 2 — Phase 1 of the Part 12 implementation order.
Verified by tests T1 and T2 (MATH_SPEC Part 9).

THIS MODULE IS ROS-FREE AND NUMPY-ONLY. That is deliberate: it is what lets a
reviewer re-run the ablation on a laptop with no Gazebo, no CUDA and no camera,
and it is what lets T1/T2 finite-difference the math without a simulator in the
loop. Nothing here may import rospy.

EVERY FRAME IS THE OPTICAL FRAME. MATH_SPEC 0.1: F_c is REP-103, +Z forward,
+X right, +Y down — NOT the Gazebo camera link frame, which looks down its +X.
The two differ by rpy = (-pi/2, 0, -pi/2). Mixing them is the most common
silent failure in visual servoing code and it does not raise: the wrong matrix
is still orthonormal, camera POSITION still matches tf, and only the servo
misbehaves. This workspace has already shipped that exact bug once
(vs_common.R_CAM_OPT was the transpose of the correct matrix), so pass the
optical-frame transform in explicitly and assert on it upstream — this module
never guesses a frame.

PIXELS, NOT NORMALISED COORDINATES. MATH_SPEC 1.4: pick one and keep s, s*,
Sigma_s, L and every gain in it. Mixing normalised features with a pixel-space
L scales the error by ~f_x, several hundred, and presents as an unstable gain
rather than as a units bug. The pixel form is the default here because
Sigma_s is naturally in px^2 (Part 5).
"""

import numpy as np

__all__ = [
    "project_normalized", "project_pixels",
    "interaction_matrix_point_normalized",
    "interaction_matrix_point_pixel",
    "stack_interaction_matrix",
    "depth_for_mode",
    "skew", "twist_transform",
    "jacobian_base_to_ee",
    "feature_jacobian_eye_in_hand",
    "feature_jacobian_eye_to_hand",
    "DEPTH_MODES",
]

DEPTH_MODES = ("current", "desired", "mean")


# --------------------------------------------------------------- projection

def project_normalized(P):
    """Implements Eq. (1): x = X/Z, y = Y/Z for a point P in F_c.

    Args:
        P: (3,) or (N, 3) points expressed in the OPTICAL frame, metres.

    Returns:
        (2,) or (N, 2) normalised coordinates, dimensionless.

    Raises:
        ValueError: if any Z <= 0. A point behind the camera has no image, and
            silently returning a finite number for it is how a divergent servo
            gets a plausible-looking error to chase.
    """
    P = np.asarray(P, dtype=float)
    single = (P.ndim == 1)
    P = np.atleast_2d(P)
    Z = P[:, 2]
    bad = ~(Z > 0.0)
    if np.any(bad):
        raise ValueError(
            "Eq. (1) needs Z > 0; %d of %d points violate it, min Z = %.6f m"
            % (int(bad.sum()), P.shape[0], float(np.min(Z))))
    xy = P[:, :2] / Z[:, None]
    return xy[0] if single else xy


def project_pixels(P, K):
    """Implements Eq. (2): u = c_x + f_x*x, v = c_y + f_y*y.

    Args:
        P: (3,) or (N, 3) points in the OPTICAL frame, metres.
        K: (3, 3) intrinsics, taken ONLY from sensor_msgs/CameraInfo.K.
            MATH_SPEC 1.1 forbids synthesising or hardcoding f_x in the
            control path: it corrupts every 1/Z term downstream and
            invalidates every depth-related result.

    Returns:
        (2,) or (N, 2) pixel coordinates.
    """
    fx, fy, cx, cy = _unpack_K(K)
    xy = np.atleast_2d(project_normalized(P))
    uv = np.column_stack([cx + fx * xy[:, 0], cy + fy * xy[:, 1]])
    return uv[0] if np.asarray(P).ndim == 1 else uv


def _unpack_K(K):
    """(f_x, f_y, c_x, c_y) from a 3x3, with MATH_SPEC 1.1's startup assertion.

    The f_x > 1.0 check is not pedantry. A CameraInfo that was never populated
    arrives as all-zeros, and an fx of 0 turns Eq. (7) into a matrix of zeros:
    the servo then reports zero feature velocity for every camera motion and
    sits still, which looks like a dead detector rather than a dead intrinsic.
    """
    K = np.asarray(K, dtype=float)
    if K.shape != (3, 3):
        raise ValueError("K must be 3x3, got %s" % (K.shape,))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if not (fx > 1.0 and fy > 1.0):
        raise ValueError(
            "degenerate intrinsics: fx=%.6f fy=%.6f, both must exceed 1.0 "
            "(MATH_SPEC 1.1). An all-zero CameraInfo looks exactly like this."
            % (fx, fy))
    return fx, fy, cx, cy


def assert_principal_point_centred(K, width, height, frac=0.1):
    """MATH_SPEC 1.1: |c_x - W/2| < 0.1*W and |c_y - H/2| < 0.1*H.

    Separate from _unpack_K because it needs the image size, which a bare K
    does not carry. Call once at startup, not per frame.
    """
    _, _, cx, cy = _unpack_K(K)
    dx, dy = abs(cx - width / 2.0), abs(cy - height / 2.0)
    if dx >= frac * width or dy >= frac * height:
        raise ValueError(
            "principal point off centre: |cx-W/2|=%.2f (limit %.2f), "
            "|cy-H/2|=%.2f (limit %.2f)"
            % (dx, frac * width, dy, frac * height))


# -------------------------------------------------------- interaction matrix

def interaction_matrix_point_normalized(x, y, Z):
    """Implements Eq. (6): L_x(x, y, Z) for one point, normalised coordinates.

        [ -1/Z    0     x/Z     x*y     -(1+x^2)    y  ]
        [   0   -1/Z    y/Z    (1+y^2)   -x*y      -x  ]

    Row order matches the twist ordering of MATH_SPEC 0.3,
    v_c = [vx vy vz wx wy wz]^T. Reordering the twist without reordering these
    columns is a silent, catastrophic error: the result is still a 2x6 matrix
    and still produces motion.

    Args:
        x, y: normalised coordinates (dimensionless), Eq. (1).
        Z: depth in METRES along the optical axis, > 0.

    Returns:
        (2, 6) interaction matrix mapping camera twist -> normalised feature
        velocity.
    """
    Z = float(Z)
    if not Z > 0.0:
        raise ValueError("Eq. (6) needs Z > 0, got %.6f m" % Z)
    x, y = float(x), float(y)
    return np.array([
        [-1.0 / Z, 0.0, x / Z, x * y, -(1.0 + x * x), y],
        [0.0, -1.0 / Z, y / Z, 1.0 + y * y, -x * y, -x],
    ], dtype=float)


def interaction_matrix_point_pixel(u, v, Z, K):
    """Implements Eq. (7): L_p = diag(f_x, f_y) * L_x(x, y, Z).

    with x = (u - c_x)/f_x and y = (v - c_y)/f_y.

    The diag() premultiplication is the whole of the pixel/normalised
    distinction. Applying L_x to pixel-valued (u, v) instead — i.e. forgetting
    to undo the intrinsics before Eq. (6) and to reapply them after — is the
    factor-of-f_x error MATH_SPEC 1.4 warns about.

    Args:
        u, v: pixel coordinates of the feature.
        Z: depth in metres, > 0.
        K: (3, 3) intrinsics from CameraInfo.K.

    Returns:
        (2, 6) matrix mapping camera twist -> PIXEL feature velocity.
    """
    fx, fy, cx, cy = _unpack_K(K)
    x = (float(u) - cx) / fx
    y = (float(v) - cy) / fy
    return np.diag([fx, fy]) @ interaction_matrix_point_normalized(x, y, Z)


def stack_interaction_matrix(uv, Z, K):
    """Implements Eq. (8): L_s = [L_p(u1,v1,Z1); ... ; L_p(uN,vN,ZN)].

    Args:
        uv: (N, 2) pixel coordinates.
        Z:  (N,) per-feature depths in metres. One depth PER FEATURE, not one
            for the set — MATH_SPEC 1.5 stacks row-pairs each with its own Z,
            and collapsing to a single Z is a modelling choice that has to be
            declared, not an implementation shortcut.
        K:  (3, 3) intrinsics.

    Returns:
        (2N, 6) stacked interaction matrix.

    Note:
        rank(L_s) <= 6, and MATH_SPEC 1.5 requires N >= 3 non-collinear points
        for rank 6 — with N = 3 four camera poses give the same image (the
        classical three-point ambiguity), so use N >= 4. This function does not
        enforce that: rank is a property of the CONFIGURATION, not of N, and a
        rank check belongs at the control law where the fallback lives. It does
        refuse N < 1.
    """
    uv = np.atleast_2d(np.asarray(uv, dtype=float))
    Z = np.atleast_1d(np.asarray(Z, dtype=float))
    if uv.shape[1] != 2:
        raise ValueError("uv must be (N, 2), got %s" % (uv.shape,))
    if uv.shape[0] != Z.shape[0]:
        raise ValueError("got %d features but %d depths; one depth per feature"
                         % (uv.shape[0], Z.shape[0]))
    if uv.shape[0] < 1:
        raise ValueError("need at least one feature")
    return np.vstack([interaction_matrix_point_pixel(uv[i, 0], uv[i, 1],
                                                     Z[i], K)
                      for i in range(uv.shape[0])])


def depth_for_mode(mode, Z_current, Z_desired):
    """Implements Eq. (9a/9b/9c): the depth used inside L-hat.

        current  Eq. (9a)  L(Z_hat)                accurate near convergence,
                                                   sensitive to depth noise
        desired  Eq. (9b)  L(Z*)                   constant, well conditioned,
                                                   biased far from goal
        mean     Eq. (9c)  1/2 (L(Z_hat) + L(Z*))  Malis' mean form

    Eq. (9c) averages the MATRICES, not the depths. L is affine in 1/Z, not in
    Z, so averaging depths gives a different matrix — and the difference grows
    exactly where the two depths disagree most, which is where the choice was
    supposed to matter. This function returns the pair to average and the
    caller averages the matrices; it never returns a mean depth.

    Returns:
        tuple of depth arrays whose interaction matrices are to be averaged
        with equal weight. Length 1 for 'current'/'desired', 2 for 'mean'.
    """
    if mode not in DEPTH_MODES:
        raise ValueError("depth_mode must be one of %s, got %r"
                         % (DEPTH_MODES, mode))
    if mode == "current":
        return (np.asarray(Z_current, dtype=float),)
    if mode == "desired":
        return (np.asarray(Z_desired, dtype=float),)
    return (np.asarray(Z_current, dtype=float),
            np.asarray(Z_desired, dtype=float))


def interaction_matrix_for_mode(uv, Z_current, Z_desired, K, mode):
    """Eq. (8) evaluated under the Eq. (9) depth policy. Returns (2N, 6)."""
    parts = [stack_interaction_matrix(uv, Z, K)
             for Z in depth_for_mode(mode, Z_current, Z_desired)]
    return sum(parts) / float(len(parts))


# ------------------------------------------------------- twist transforms

def skew(a):
    """Implements the [a]_x of Eq. (10).

        [  0  -a3   a2 ]
        [  a3   0  -a1 ]
        [ -a2   a1   0 ]
    """
    a = np.asarray(a, dtype=float).reshape(3)
    return np.array([
        [0.0, -a[2], a[1]],
        [a[2], 0.0, -a[0]],
        [-a[1], a[0], 0.0],
    ], dtype=float)


def twist_transform(R, t):
    """Implements Eq. (10): the adjoint cV_e for twists ordered [v; omega].

        cV_e = [ cR_e   [ct_e]_x cR_e ]
               [  0          cR_e     ]

    Args:
        R: (3, 3) cR_e, rotating a vector from F_e into F_c.
        t: (3,) ct_e, the origin of F_e expressed in F_c.

    Returns:
        (6, 6) matrix taking a twist expressed in F_e to the same twist
        expressed in F_c.

    This ordering is [linear; angular], matching MATH_SPEC 0.3 and Eq. (6)'s
    columns. Libraries differ — KDL and several screw-theory texts use
    [angular; linear] — and swapping the halves produces a 6x6 that is still
    invertible and still moves the arm. Nothing raises. T2 is what catches it.
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError("R must be 3x3, got %s" % (R.shape,))
    orth = np.max(np.abs(R.T @ R - np.eye(3)))
    if orth > 1e-8:
        raise ValueError("R is not orthonormal: max|R'R - I| = %.3e > 1e-8"
                         % orth)
    if abs(np.linalg.det(R) - 1.0) > 1e-8:
        raise ValueError("R has det %.9f, expected +1 (a reflection here is a "
                         "transposed or mirrored frame, not a rotation)"
                         % np.linalg.det(R))
    V = np.zeros((6, 6))
    V[:3, :3] = R
    V[:3, 3:] = skew(t) @ R
    V[3:, 3:] = R
    return V


def jacobian_base_to_ee(J_base, R_eb):
    """Implements Eq. (12): eJ_e = blkdiag(eR_b, eR_b) * bJ_e.

    Args:
        J_base: (6, n) geometric Jacobian expressed in the BASE frame.
        R_eb:   (3, 3) eR_b, rotating a vector from F_b into F_e. This is the
                TRANSPOSE of the FK rotation bR_e. Passing bR_e here is an
                orthonormal, non-raising, entirely wrong answer — see the
                module docstring.

    Returns:
        (6, n) Jacobian expressed in the end-effector frame.
    """
    J_base = np.asarray(J_base, dtype=float)
    if J_base.ndim != 2 or J_base.shape[0] != 6:
        raise ValueError("J_base must be (6, n), got %s" % (J_base.shape,))
    R_eb = np.asarray(R_eb, dtype=float)
    T = np.zeros((6, 6))
    T[:3, :3] = R_eb
    T[3:, 3:] = R_eb
    return T @ J_base


# ------------------------------------------------- feature-to-joint mapping

def feature_jacobian_eye_in_hand(L_s, V_ce, J_ee):
    """Implements Eq. (11): s_dot = L_s * cV_e * eJ_e(q) * u = L_s * W(q) * u.

    Args:
        L_s:  (2N, 6) stacked interaction matrix, Eq. (8).
        V_ce: (6, 6) cV_e from Eq. (10).
        J_ee: (6, n) geometric Jacobian in the END-EFFECTOR frame, Eq. (12).
              n is 6 for the generic stand-in and 5 for the real potato_arm;
              nothing here is 6-specific.

    Returns:
        (L_s @ W, W) where W = cV_e @ eJ_e is MATH_SPEC 0.3's W(q), so a caller
        can weight or damp the two separately without recomputing.
    """
    L_s = np.asarray(L_s, dtype=float)
    W = np.asarray(V_ce, dtype=float) @ np.asarray(J_ee, dtype=float)
    if L_s.shape[1] != 6 or W.shape[0] != 6:
        raise ValueError("shape mismatch: L_s is %s, W is %s; Eq. (11) needs "
                         "L_s (2N,6) and W (6,n)" % (L_s.shape, W.shape))
    return L_s @ W, W


def feature_jacobian_eye_to_hand(L_s, V_cb, J_be):
    """Implements Eq. (13): s_dot = -L_s * cV_b * bJ_e(q) * u.

    The camera is fixed and the TARGET moves with the arm, so the relative
    motion reverses sign. That leading minus is the entire difference from
    Eq. (11), and dropping it gives a controller that drives the error up at
    exactly the rate it should drive it down — a textbook divergence with no
    other symptom.

    MATH_SPEC 2.2: do not reason your way to this sign, measure it. Test T2
    finite-differences both mountings.

    Args:
        L_s:  (2N, 6) stacked interaction matrix.
        V_cb: (6, 6) cV_b, CONSTANT — the camera does not move.
        J_be: (6, n) base-frame Jacobian REFERENCED AT THE BASE ORIGIN, i.e.
            the spatial twist: build it with
            ``chain.jacobian_base(q, point=np.zeros(3))``.

            THIS IS NOT THE CONVENTIONAL GEOMETRIC JACOBIAN. "bJ_e" reads as
            the usual one, whose linear rows give the velocity of the EE
            origin, and that does NOT satisfy Eq. (13). Measured under T2 on a
            random 6R chain:

                reference = EE origin (conventional)   rel err 5.144e-01
                reference = BASE origin (spatial)      rel err 1.232e-09
                reference = the tracked point          rel err 5.002e-01

            MATH_SPEC 2.2's own wording settles it — it says cV_b is CONSTANT,
            and an adjoint relocating from the EE origin would be a function of
            q. Recorded as DESIGN_DECISIONS D-17.

    Returns:
        (-L_s @ W, W) with W = cV_b @ bJ_e.
    """
    L_s = np.asarray(L_s, dtype=float)
    W = np.asarray(V_cb, dtype=float) @ np.asarray(J_be, dtype=float)
    if L_s.shape[1] != 6 or W.shape[0] != 6:
        raise ValueError("shape mismatch: L_s is %s, W is %s" % (L_s.shape,
                                                                 W.shape))
    return -(L_s @ W), W
