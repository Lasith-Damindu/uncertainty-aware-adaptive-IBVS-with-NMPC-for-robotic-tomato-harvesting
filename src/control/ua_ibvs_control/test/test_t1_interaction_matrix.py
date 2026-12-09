"""Test T1 — MATH_SPEC Part 9.

    L_x from Eq. (6) vs. central finite difference of Eq. (1) under 12 random
    twists.  Pass criterion: ||L_num - L_ana||_inf < 1e-6.

The finite difference is taken through the RIGID-BODY MOTION of Eq. (3), not
through Eq. (5) — differentiating (5) against (6) would only check that the
algebra was copied consistently, which is not the claim. The claim is that
Eq. (6) predicts what actually happens to the image when the camera moves, so
the reference has to start from the camera pose.

Tolerance is not negotiable (MATH_SPEC Part 12: "If a test fails, fix the
code — never loosen the tolerance to make it pass"). 1e-6 is comfortably above
the O(h^2) truncation floor of a central difference at h = 1e-6 in float64 and
comfortably below any real modelling error.
"""

import numpy as np
import pytest

from ua_ibvs_control.geometry import (
    interaction_matrix_point_normalized,
    interaction_matrix_point_pixel,
    stack_interaction_matrix,
    interaction_matrix_for_mode,
    project_normalized,
    project_pixels,
    skew,
)

TOL = 1e-6
N_TWISTS = 12
SEED = 20260817


def exp_se3(twist, dt):
    """Camera pose after moving with constant twist `twist` for time dt.

    Twist is [v; omega] expressed in the CAMERA frame, so the camera's own
    frame at time dt relative to time 0 is exp([omega]_x dt) with the
    translation integrated in that same moving frame. Returns (R, t) such that
    a point P_0 in the ORIGINAL camera frame is P_dt = R^T (P_0 - t) in the new
    one.
    """
    v = np.asarray(twist[:3], dtype=float)
    w = np.asarray(twist[3:], dtype=float)
    th = np.linalg.norm(w) * dt
    K = skew(w / np.linalg.norm(w)) if np.linalg.norm(w) > 0 else np.zeros((3, 3))
    # abs(): dt is NEGATIVE on the backward half of every central difference,
    # and `th < 1e-14` was therefore true for it always — the backward pose
    # collapsed to identity and every rotation row came out at exactly half its
    # true value. The first version of this file had that bug and T1 caught it,
    # which is the entire argument for finite-differencing rather than
    # re-deriving Eq. (5) by hand.
    if abs(th) < 1e-14:
        R = np.eye(3)
        V = np.eye(3) * dt
    else:
        R = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
        # integral of exp([w]_x s) ds from 0 to dt, for the translation
        n = np.linalg.norm(w)
        V = (np.eye(3) * dt
             + (1.0 - np.cos(th)) / (n * n) * skew(w)
             + (th - np.sin(th)) / (n ** 3) * (skew(w) @ skew(w)))
    return R, V @ v


def move_point(P0, twist, dt):
    """Where a STATIC world point lands in the camera frame after the motion."""
    R, t = exp_se3(twist, dt)
    return R.T @ (np.asarray(P0, dtype=float) - t)


def random_twists(rng, n):
    """Unit-scaled twists: mixed translation and rotation, no degenerate zeros.

    Pure-translation and pure-rotation twists are included explicitly because
    they are the two cases where a swapped [v; omega] ordering would still
    agree by accident on one half of the matrix.
    """
    tw = [np.array([1.0, 0, 0, 0, 0, 0]),
          np.array([0, 1.0, 0, 0, 0, 0]),
          np.array([0, 0, 1.0, 0, 0, 0]),
          np.array([0, 0, 0, 1.0, 0, 0]),
          np.array([0, 0, 0, 0, 1.0, 0]),
          np.array([0, 0, 0, 0, 0, 1.0])]
    while len(tw) < n:
        v = rng.uniform(-1.0, 1.0, 6)
        if np.linalg.norm(v) > 0.2:
            tw.append(v / np.linalg.norm(v))
    return tw[:n]


def random_points(rng, n):
    """Points in front of the camera, spread across the working depth range.

    0.2-3.0 m brackets MATH_SPEC 0.2's assertion band (0.15 < median Z < 8.0)
    and this rig's actual working range, and keeps x, y inside a plausible FOV
    so the pixel-space check is not evaluated at absurd image coordinates.
    """
    Z = rng.uniform(0.20, 3.0, n)
    x = rng.uniform(-0.7, 0.7, n)
    y = rng.uniform(-0.4, 0.4, n)
    return np.column_stack([x * Z, y * Z, Z])


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(SEED)


def test_t1_normalized_matches_finite_difference(rng):
    """Eq. (6) vs central difference of Eq. (1). This is the T1 pass criterion."""
    pts = random_points(rng, 8)
    twists = random_twists(rng, N_TWISTS)
    h = 1e-6

    worst = 0.0
    worst_where = None
    for P0 in pts:
        x, y = project_normalized(P0)
        Z = P0[2]
        L_ana = interaction_matrix_point_normalized(x, y, Z)
        for tw in twists:
            s_plus = project_normalized(move_point(P0, tw, +h))
            s_minus = project_normalized(move_point(P0, tw, -h))
            num = (s_plus - s_minus) / (2.0 * h)      # d(x,y)/dt under `tw`
            ana = L_ana @ tw                          # Eq. (6) prediction
            err = float(np.max(np.abs(num - ana)))
            if err > worst:
                worst, worst_where = err, (P0.copy(), tw.copy())

    assert worst < TOL, (
        "T1 FAILED: max |L_num - L_ana|_inf = %.3e > tol = %.3e "
        "over %d points x %d twists; worst at P=%s twist=%s"
        % (worst, TOL, len(pts), len(twists),
           np.round(worst_where[0], 6).tolist(),
           np.round(worst_where[1], 4).tolist()))


def test_t1_pixel_matches_finite_difference(rng):
    """Eq. (7) vs central difference of Eq. (2), in PIXELS.

    Separate from the normalised check because Eq. (7) is where the
    diag(fx, fy) premultiplication lives, and MATH_SPEC 1.4 says a mix-up here
    scales the error by ~fx and presents as an unstable gain rather than as a
    units bug.

    fx here is the value ua_ibvs_sim's own geometry implies:
    (640/2)/tan(1.481/2) = 350.8 px. Using a round number instead would let a
    factor-of-fx error hide behind a coincidence.
    """
    w, hgt, hfov = 640, 360, 1.481
    fx = (w / 2.0) / np.tan(hfov / 2.0)
    K = np.array([[fx, 0.0, w / 2.0],
                  [0.0, fx, hgt / 2.0],
                  [0.0, 0.0, 1.0]])

    pts = random_points(rng, 8)
    twists = random_twists(rng, N_TWISTS)
    h = 1e-6

    worst = 0.0
    for P0 in pts:
        u, v = project_pixels(P0, K)
        L_ana = interaction_matrix_point_pixel(u, v, P0[2], K)
        for tw in twists:
            num = (project_pixels(move_point(P0, tw, +h), K)
                   - project_pixels(move_point(P0, tw, -h), K)) / (2.0 * h)
            worst = max(worst, float(np.max(np.abs(num - L_ana @ tw))))

    # The finite difference is now in px/s, so the same absolute tolerance is
    # ~fx times TIGHTER in relative terms than the normalised check. Scale it
    # by fx to keep the two tests equally strict rather than accidentally
    # making this one a stricter test that happens to pass.
    tol_px = TOL * fx
    assert worst < tol_px, (
        "T1 (pixels) FAILED: max |L_num - L_ana|_inf = %.3e px/s > tol = "
        "%.3e px/s (= %.3e * fx, fx = %.3f)" % (worst, tol_px, TOL, fx))


def test_t1_stacking_is_blockwise(rng):
    """Eq. (8): row-pair i of L_s is exactly L_p of feature i.

    A stack that transposed or interleaved the pairs would still be (2N, 6) and
    would still produce motion.
    """
    fx = 350.8
    K = np.array([[fx, 0, 320.0], [0, fx, 180.0], [0, 0, 1.0]])
    pts = random_points(rng, 5)
    uv = np.array([project_pixels(P, K) for P in pts])
    Z = pts[:, 2]

    L_s = stack_interaction_matrix(uv, Z, K)
    assert L_s.shape == (2 * len(pts), 6)
    for i in range(len(pts)):
        expected = interaction_matrix_point_pixel(uv[i, 0], uv[i, 1], Z[i], K)
        block = L_s[2 * i:2 * i + 2, :]
        assert np.allclose(block, expected, atol=0.0, rtol=0.0), (
            "row-pair %d of Eq. (8) is not L_p of feature %d" % (i, i))


def test_t1_depth_mode_mean_averages_matrices_not_depths(rng):
    """Eq. (9c) is 1/2(L(Z) + L(Z*)), NOT L(mean(Z, Z*)).

    L is affine in 1/Z, so the two differ, and they differ most exactly where
    current and desired depth disagree most — which is where the choice of
    depth mode was supposed to matter. Getting this wrong produces a
    well-behaved controller that is answering a different question.
    """
    fx = 350.8
    K = np.array([[fx, 0, 320.0], [0, fx, 180.0], [0, 0, 1.0]])
    uv = np.array([[400.0, 250.0]])
    Z_cur, Z_des = np.array([0.30]), np.array([1.20])

    got = interaction_matrix_for_mode(uv, Z_cur, Z_des, K, "mean")
    want = 0.5 * (stack_interaction_matrix(uv, Z_cur, K)
                  + stack_interaction_matrix(uv, Z_des, K))
    assert np.allclose(got, want, atol=1e-12)

    naive = stack_interaction_matrix(uv, 0.5 * (Z_cur + Z_des), K)
    gap = float(np.max(np.abs(got - naive)))
    assert gap > 1.0, (
        "averaging depths instead of matrices should differ materially here "
        "(Z=0.30 vs 1.20); measured max gap %.6f px/s, expected > 1.0. If this "
        "fires, the test inputs no longer exercise the distinction." % gap)


def test_t1_rejects_non_positive_depth():
    """MATH_SPEC 1.1 requires Z > 0; a point behind the camera has no image."""
    with pytest.raises(ValueError, match="Z > 0"):
        interaction_matrix_point_normalized(0.1, 0.1, 0.0)
    with pytest.raises(ValueError, match="Z > 0"):
        interaction_matrix_point_normalized(0.1, 0.1, -0.5)


def test_t1_rejects_degenerate_intrinsics():
    """An unpopulated CameraInfo is all zeros and must not pass silently."""
    K0 = np.zeros((3, 3))
    with pytest.raises(ValueError, match="degenerate intrinsics"):
        interaction_matrix_point_pixel(320.0, 180.0, 1.0, K0)
