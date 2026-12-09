"""Target-motion feed-forward, report eq. (20) (readiness T3.2, H2)."""
import numpy as np
import pytest

from visual_servo_control import feedforward as FF
from visual_servo_control import params as P
from visual_servo_core import blob_track as T


def test_static_target_moving_camera_gives_no_target_term():
    Js = np.array([[300.0, 0.0, 10.0], [0.0, 280.0, -5.0]])
    qdot = np.array([0.02, -0.01, 0.05])
    s_dot_kf = Js @ qdot                      # all image motion is the camera's
    assert np.allclose(FF.target_image_velocity(s_dot_kf, Js, qdot), 0.0)


def test_moving_target_static_camera_is_the_track_velocity():
    Js = np.eye(2) * 300.0
    assert np.allclose(FF.target_image_velocity([12.0, -3.0], Js, [0.0, 0.0]), [12.0, -3.0])


def test_vector_feeds_only_u_and_v():
    assert FF.feedforward_vector([4.0, -2.0], 3).tolist() == [4.0, -2.0, 0.0]


def run(feedforward, v_target=(10.0, -6.0), lam=1.0, dt=0.2, steps=150, noise_px=0.0,
        seed=0):
    """Closed loop: s_{k+1} = s_k + (Js q_dot + v_t) dt, law of ibvs_node."""
    rng = np.random.default_rng(seed)
    Js = np.array([[300.0, 20.0], [-15.0, 280.0]])
    Jp = np.linalg.pinv(Js)
    s, goal = np.array([340.0, 200.0]), np.array([320.0, 180.0])
    v_t = np.asarray(v_target, float)
    est = FF.TargetVelocity(meas_px=max(noise_px, 0.5), accel_px_s2=400.0)
    qdot_prev, errs, rates = None, [], []
    for _ in range(steps):
        meas = s + rng.normal(0.0, noise_px, 2) if noise_px else s
        cam = None if qdot_prev is None else Js @ qdot_prev * dt
        v_hat, hits = est.update(meas[0], meas[1], dt, cam)
        e = meas - goal
        ff = np.zeros(2)
        if feedforward and hits >= 3:
            ff = FF.feedforward_vector(v_hat, 2)
        qdot = -(Jp @ (lam * e + ff))
        s = s + (Js @ qdot + v_t) * dt
        qdot_prev = qdot
        errs.append(s - goal)
        rates.append(qdot)
    return np.array(errs), np.array(rates)


def test_proportional_law_lags_by_v_over_lambda():
    """Report (18): steady-state error -v/lambda for a drifting target."""
    errs, _ = run(False)
    assert np.allclose(errs[-1], [10.0, -6.0], atol=1e-6)   # e_ss = v dt / (lam dt)


def test_feedforward_removes_the_lag():
    errs, _ = run(True)
    assert np.linalg.norm(errs[-1]) < 0.05


def test_feedforward_under_noise_lag_and_spread():
    """With 2 px measurement noise the lag still falls; the command spread is
    what H2 checks against 1.2x (measured in the kinematic study, not here)."""
    e_p, q_p = run(False, noise_px=2.0, steps=300)
    e_f, q_f = run(True, noise_px=2.0, steps=300)
    lag_p = np.linalg.norm(np.median(e_p[100:], axis=0))
    lag_f = np.linalg.norm(np.median(e_f[100:], axis=0))
    assert lag_f < 0.25 * lag_p
    assert np.isfinite(np.std(q_f[100:], axis=0)).all()


def test_literal_eq20_feeds_the_command_back_and_diverges():
    """Why TargetVelocity subtracts BEFORE the filter (feedforward.py header)."""
    Js = np.array([[300.0, 20.0], [-15.0, 280.0]])
    Jp = np.linalg.pinv(Js)
    s, goal, v_t, dt = np.array([340.0, 200.0]), np.array([320.0, 180.0]), np.array([10.0, -6.0]), 0.2
    trk = T.Tracker(meas_px=0.5, accel_px_s2=400.0)
    qdot_prev, peak = None, 0.0
    for _ in range(60):
        trk.step([(s[0], s[1], 30.0)], dt, 1e9)
        tr = trk.tracks[0]
        ff = np.zeros(2)
        if tr.hits >= 3 and qdot_prev is not None:
            ff = FF.target_image_velocity(tr.x[2:4], Js, qdot_prev)
        qdot = -(Jp @ (s - goal + ff))
        s = s + (Js @ qdot + v_t) * dt
        qdot_prev = qdot
        peak = max(peak, float(np.linalg.norm(s - goal)))
    assert peak > 100.0


def test_estimator_reports_the_target_velocity_under_camera_motion():
    est = FF.TargetVelocity(0.5, 400.0)
    u, v, dt = 100.0, 50.0, 0.2
    for k in range(30):
        cam = np.array([3.0, -2.0]) if k else None      # camera-induced px per frame
        if k:
            u, v = u + 3.0 + 8.0 * dt, v - 2.0 + 0.0 * dt
        vel, hits = est.update(u, v, dt, cam)
    assert np.allclose(vel, [8.0, 0.0], atol=0.02) and hits == 30   # filter still settling


def test_command_spread():
    cs = FF.CommandSpread()
    assert cs.std() is None
    cs.add([0.0, 1.0])
    cs.add([2.0, 1.0])
    assert cs.std().tolist() == pytest.approx([np.sqrt(2.0), 0.0])


def test_flag_is_off_by_default_and_mapped():
    assert P.SPEC["feedforward"][1] is False
    assert P.ATTR["feedforward"] == "feedforward"
    assert P.ATTR["feedforward_min_hits"] == "feedforward_min_hits"
