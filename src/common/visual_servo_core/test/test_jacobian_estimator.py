"""Tests for the online Jacobian estimator (Broyden secant / RLS).

Each test can fail for the reason it names: the algebra of the update, each
of the skip/reset gates, and the closed-loop claim that the estimator recovers
from a miscalibrated analytic model that the analytic law alone does not.
"""
import numpy as np
import pytest

from visual_servo_core.jacobian_estimator import JacobianEstimator


RNG = np.random.default_rng(7)


def _analytic():
    """A well-conditioned 3x5 'analytic' Jacobian, px/rad."""
    return np.array([[400.0, -120.0, 60.0, 30.0, 0.0],
                     [50.0, 380.0, -200.0, 90.0, 20.0],
                     [10.0, -40.0, 150.0, -60.0, 5.0]])


def _miscalibration(J_an, scale=1.25, rot_deg=12.0):
    """True Jacobian = image-plane rotation and focal error applied to J_an."""
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    A = np.array([[scale * c, -scale * s, 0.0],
                  [scale * s, scale * c, 0.0],
                  [0.0, 0.0, 1.1]])
    return A @ J_an


# ------------------------------------------------------------------ algebra
def test_disabled_mode_returns_analytic_and_never_updates():
    est = JacobianEstimator(mode="none")
    J = _analytic()
    assert np.array_equal(est.estimate(J), J)
    r = est.update(np.ones(3), np.ones(5) * 0.01, J)
    assert not r.updated and est.n_updates == 0


def test_broyden_alpha_one_satisfies_secant_condition():
    """With alpha = 1 the updated estimate reproduces the observed step exactly."""
    est = JacobianEstimator(mode="broyden", alpha=1.0, eps=1e-12,
                            innovation_max=1e9, beta_reset=1e9)
    J_an = _analytic()
    J_true = _miscalibration(J_an)
    dq = np.array([0.01, -0.02, 0.015, 0.0, 0.005])
    de = J_true @ dq
    r = est.update(de, dq, J_an)
    assert r.updated and not r.reset
    np.testing.assert_allclose(est.estimate(J_an) @ dq, de, rtol=1e-6)


def test_broyden_update_is_rank_one_along_the_step():
    est = JacobianEstimator(mode="broyden", alpha=0.5, innovation_max=1e9,
                            beta_reset=1e9)
    J_an = _analytic()
    dq = np.array([0.0, 0.02, 0.0, 0.0, 0.0])
    est.update(_miscalibration(J_an) @ dq, dq, J_an)
    assert np.linalg.matrix_rank(est.D, tol=1e-9) == 1
    # Directions orthogonal to the step are untouched.
    orth = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(est.D @ orth, 0.0, atol=1e-12)


@pytest.mark.parametrize("mode", ["broyden", "rls"])
def test_converges_to_true_jacobian_under_persistent_excitation(mode):
    est = JacobianEstimator(mode=mode, alpha=0.6, innovation_max=1e9,
                            beta_reset=1e9)
    J_an = _analytic()
    J_true = _miscalibration(J_an)
    err0 = np.linalg.norm(J_true - J_an)
    for _ in range(300):
        dq = RNG.normal(0.0, 0.02, 5)
        est.update(J_true @ dq, dq, J_an)
    err = np.linalg.norm(J_true - est.estimate(J_an))
    assert err < 0.02 * err0, "residual %.3g of initial %.3g" % (err, err0)


def test_rls_covariance_stays_bounded_without_excitation():
    est = JacobianEstimator(mode="rls", gamma=0.9, p_max=100.0)
    J_an = _analytic()
    dq = np.array([0.01, 0.0, 0.0, 0.0, 0.0])        # one direction only
    for _ in range(500):
        est.update(J_an @ dq, dq, J_an)
    assert np.max(np.diag(est.P)) <= 100.0 + 1e-9
    assert np.allclose(est.P, est.P.T)


# -------------------------------------------------------------------- gates
def test_small_step_is_skipped_with_reason():
    est = JacobianEstimator(mode="broyden", delta_min=1e-3)
    r = est.update(np.ones(3), np.full(5, 1e-5), _analytic())
    assert not r.updated and "delta_min" in r.reason
    assert est.n_skipped == 1 and not np.any(est.D)


def test_large_innovation_is_skipped_as_target_motion():
    est = JacobianEstimator(mode="broyden", innovation_max=40.0)
    J_an = _analytic()
    dq = np.full(5, 0.01)
    r = est.update(J_an @ dq + np.array([200.0, 0.0, 0.0]), dq, J_an)
    assert not r.updated and "innovation" in r.reason
    assert not np.any(est.D)


def test_non_finite_input_is_skipped():
    est = JacobianEstimator(mode="rls")
    r = est.update(np.array([np.nan, 0.0, 0.0]), np.full(5, 0.01), _analytic())
    assert not r.updated and est.n_skipped == 1


def test_drift_beyond_beta_resets_to_analytic():
    est = JacobianEstimator(mode="broyden", alpha=1.0, beta_reset=0.05,
                            innovation_max=1e9)
    J_an = _analytic()
    J_far = 2.0 * J_an                       # 100 % error, far beyond 5 %
    dq = np.array([0.02, 0.01, -0.01, 0.0, 0.0])
    r = est.update(J_far @ dq, dq, J_an)
    assert r.reset and "beta_reset" in r.reason
    assert not np.any(est.D) and est.n_resets == 1


def test_invalid_configuration_is_refused():
    with pytest.raises(ValueError):
        JacobianEstimator(mode="kalman")
    with pytest.raises(ValueError):
        JacobianEstimator(alpha=0.0)
    with pytest.raises(ValueError):
        JacobianEstimator(mode="rls", gamma=1.5)


# -------------------------------------------------------------- closed loop
def _servo(J_true, J_an, est, lam=0.5, steps=60, damping=0.06):
    """Discrete IBVS on a linear plant e+ = e + J_true dq; returns |e| history."""
    e = np.array([60.0, -45.0, 12.0])
    hist = [np.linalg.norm(e)]
    prev = None
    for _ in range(steps):
        if prev is not None:
            est.update(e - prev[0], prev[1], J_an)
        J = est.estimate(J_an)
        Jp = J.T @ np.linalg.inv(J @ J.T + damping ** 2 * np.eye(3))
        dq = -lam * Jp @ e
        e_new = e + J_true @ dq + RNG.normal(0.0, 0.2, 3)   # 0.2 px noise
        prev = (e, dq)
        e = e_new
        hist.append(np.linalg.norm(e))
    return np.array(hist)


def test_closed_loop_estimator_recovers_from_miscalibration():
    """With a strongly miscalibrated model the analytic law converges slowly
    and with cross-coupling; the Broyden-corrected law reaches the pixel
    tolerance in fewer frames."""
    J_an = _analytic()
    J_true = _miscalibration(J_an, scale=0.55, rot_deg=35.0)
    h_an = _servo(J_true, J_an, JacobianEstimator(mode="none"))
    h_br = _servo(J_true, J_an, JacobianEstimator(mode="broyden", alpha=0.5,
                                                  beta_reset=2.0))
    tol = 2.0
    first = lambda h: int(np.argmax(h < tol)) if np.any(h < tol) else len(h)
    assert first(h_br) < first(h_an), (first(h_br), first(h_an))
    assert h_br[-1] < tol


def test_closed_loop_estimator_is_harmless_when_model_is_exact():
    J_an = _analytic()
    h_an = _servo(J_an, J_an, JacobianEstimator(mode="none"))
    h_br = _servo(J_an, J_an, JacobianEstimator(mode="broyden"))
    assert h_br[-1] < 2.0 and h_an[-1] < 2.0
