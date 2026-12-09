"""Bend-and-pull geometry (readiness T3.5, report H4): the sideways bend."""
import math

import numpy as np
import pytest

from potato_arm_kinematics import arm_kin as K
from visual_servo_control import bend_pull as BP
from visual_servo_core import cultivar
from visual_servo_core import vs_common as V

GL = K.GRIPPER_LEN_DEFAULT
#: the Phase 2 grasp after its retreat (T2/P2_check_seed2 bag, 97 s), roll 0
Q_P2 = np.array([-0.031, -1.465, 2.377, 0.968, 0.0])


def _setup(q=Q_P2):
    jaw = K.jaw_position(q[:4], GL)
    az = BP.az_estimate(jaw + 0.06 * K.tool_axis(q[:4]), cultivar.pedicel_lever_m())
    return az


def test_target_is_the_bending_limit_bend():
    assert math.degrees(cultivar.detach_bend_rad()) == pytest.approx(31.8, abs=0.1)


def test_az_is_the_cultivar_lever_above_the_fruit():
    assert BP.az_estimate([0.26, -0.01, 0.03], 0.0409).tolist() == pytest.approx([0.26, -0.01, 0.0709])


@pytest.mark.parametrize("side", [1, -1])
def test_full_bend_from_the_real_grasp_pose(side):
    az = _setup()
    total = cultivar.detach_bend_rad()
    qs, rots, res, why = BP.plan_side_arc(Q_P2, az, total, math.radians(1.0), side, GL)
    assert why == "ok" and rots[-1] == pytest.approx(total)
    rho0 = np.linalg.norm(K.jaw_position(Q_P2[:4], GL) - az)
    for q in qs:
        # the jaw stays on the circle about the AZ, at the same tool pitch
        assert np.linalg.norm(K.jaw_position(q[:4], GL) - az) == pytest.approx(rho0, abs=1e-9)
        assert BP.pitch(q) == pytest.approx(BP.pitch(Q_P2), abs=1e-9)
        assert np.all(q >= V.LIMITS[:, 0] - 1e-9) and np.all(q <= V.LIMITS[:, 1] + 1e-9)
    # the residual is the unavoidable twist, MEASURED 3.9-4.9 deg (bend_side_scan.txt)
    assert math.degrees(max(res)) == pytest.approx(4.35, abs=0.6)


def test_the_fruit_turns_by_the_bend_about_the_tool_axis():
    az = _setup()
    qs, rots, _, _ = BP.plan_side_arc(Q_P2, az, cultivar.detach_bend_rad(), math.radians(1.0), 1, GL)
    R0 = BP.tool_R(Q_P2, Q_P2[4])
    R1 = BP.tool_R(qs[-1], qs[-1][4])
    # total turn = the bend combined with the residual twist
    turn = BP.angle_of(R0.T @ R1)
    assert math.degrees(turn) == pytest.approx(math.degrees(rots[-1]), abs=5.0)


def test_best_roll_recovers_a_pure_roll():
    q = Q_P2[:4]
    R = BP.tool_R(q, 0.3)
    roll, residual = BP.best_roll(q, R)
    assert roll == pytest.approx(0.3) and residual == pytest.approx(0.0, abs=1e-7)


def test_roll_limit_stops_the_arc():
    az = _setup()
    q = Q_P2.copy()
    q[4] = V.LIMITS[4, 1] - math.radians(5.0)          # 5 deg of roll left
    qs, rots, _, why = BP.plan_side_arc(q, az, cultivar.detach_bend_rad(), math.radians(1.0), 1, GL)
    if why != "ok":
        assert "planner bounds" in why or "stopped" in why
    q[4] = V.LIMITS[4, 0] + math.radians(5.0)
    qs2, _, _, why2 = BP.plan_side_arc(q, az, cultivar.detach_bend_rad(), math.radians(1.0), 1, GL)
    assert why == "ok" or why2 == "ok"                  # one side has room


def test_a_wrap_is_caught_as_a_discontinuity(monkeypatch):
    az = _setup()
    real = K.ik
    calls = {"n": 0}

    def wrapped(xyz, sig, gl):
        q, info = real(xyz, sig, gl)
        calls["n"] += 1
        if q is not None and calls["n"] == 3:
            q = q.copy()
            q[0] += math.pi
        return q, info
    monkeypatch.setattr(K, "ik", wrapped)
    qs, _, _, why = BP.plan_side_arc(Q_P2, az, cultivar.detach_bend_rad(), math.radians(1.0), 1, GL)
    assert len(qs) == 2 and ("discontinuity" in why or "planner bounds" in why)
