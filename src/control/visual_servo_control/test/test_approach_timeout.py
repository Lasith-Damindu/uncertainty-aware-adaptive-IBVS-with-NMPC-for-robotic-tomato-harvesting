"""A fine approach that times out must not advance onto the fruit (readiness T1.2).

Drives the real _cycle_fsm and the real _fine_approach_ibvs with a servo that
never converges; everything around them is stubbed. Defect #2: with
pick_diagnostics:=false the timed-out approach used to fall through to
`return True` and the open-loop advance ran anyway.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from visual_servo_control import grasp_sequencer_node as G


@pytest.fixture(autouse=True)
def _rclpy_running(monkeypatch):
    monkeypatch.setattr(G.rclpy, "ok", lambda: True)


class Log:
    def __init__(self):
        self.lines = []

    def info(self, m, **_):
        self.lines.append(("info", m))

    def warn(self, m, **_):
        self.lines.append(("warn", m))

    def error(self, m, **_):
        self.lines.append(("error", m))


def seq(abort):
    s = object.__new__(G.Sequencer)
    s.t = 0.0
    s.calls = []
    log = Log()
    s.get_logger = lambda: log
    s.log = log
    s._now = lambda: s.t
    s._sleep = lambda dt: setattr(s, "t", s.t + dt)
    s._set_stage = lambda name, detail="": s.calls.append(("stage", name))
    s._enter_state = lambda st: s.calls.append(("state", st))

    class AnyState:                         # the enum lives in __init__
        def __getattr__(self, name):
            return name.lower()
    s.State = AnyState()
    s._publish_fsm_state = lambda: None
    s._update_perception = lambda: None
    s.ap = NS(tick=lambda now: None, latest=None, locked=None, loss=0,
              detect=lambda now: None, go=lambda *a: None)

    # configuration under test
    s.approach_timeout_abort = abort
    s.pick_diagnostics = False
    s.grasp_verify = "sensors"
    s.grasp_verification_fix = False
    s.servo_timeout = 5.0                   # sim s; the servo never converges
    s.converged = False
    s.max_picks, s.max_search_sweeps = 1, 0
    s.approach_body_clearance = False
    s.view_acquisition = False

    # the cycle around the approach
    s._desingularize = lambda: (True, "ok")
    s._verify_nonsingular = lambda: (True, "ok")
    s._blob_search = lambda: (True, "ok")
    s._candidate_ranking = lambda: (True, "ok")
    cand = dict(id=1, xyz=np.array([0.312, -0.011, 0.026]))
    queue = [cand]
    s._pick_queue, s._pick_queue_idx = queue, 0

    def select():
        if s._pick_queue_idx >= len(s._pick_queue):
            return None
        s._pick_queue_idx += 1
        return s._pick_queue[s._pick_queue_idx - 1]
    s._select_from_queue = select
    s._picks_attempted = s._picks_succeeded = s._picks_placed = 0
    s.legacy_harvest_count = False
    s.target_retention = False
    s._retention = []
    s._coarse_approach_pbvs = lambda xyz: (True, "coarse approach done")

    # inside the real _fine_approach_ibvs
    s._enable = lambda on: s.calls.append(("enable", on))
    s._target_lost = lambda seen: None
    s._clearance_check = lambda xyz: None
    s._servo_switch = lambda on: s.calls.append(("servo_switch", on)) or True

    # what must NOT run after a timeout
    s._verify_grasp_distance = lambda: s.calls.append(("verify_distance",)) or (True, "ok")
    s._move_jaw_to = lambda *a, **k: s.calls.append(("advance",)) or (False, "stub: stop here")
    s._retreat_to_standoff = lambda xyz, stage="": s.calls.append(("retreat", stage)) or (True, "ok")

    # bookkeeping after the queue
    s._cycle_start_time = 0.0
    s._cycle_times = []
    s._log_state_timing = lambda: None
    s._log_summary = lambda: None
    s._finish = lambda verdict, why, poses=None: s.calls.append(("finish", verdict)) or False
    s._fruit_poses = lambda: {}
    s.q = np.array([0.0, -2.0995, 2.7322, 1.3708, 0.0])
    s.gripper_len = G.K.GRIPPER_LEN_DEFAULT
    s._servo_param = lambda name, default, **k: default
    s.get_parameter = lambda n: NS(value=0.0)
    s._fruit_radius_m = 0.02735
    s.approach_slow_zone, s.approach_slow_speed = 0.015, 0.003
    s.slow_whole_advance = False
    s._send_grip = lambda x: None            # D-73: the jaw is opened before the advance
    s.grip_settle_s = 0.0
    s.advance_speed = 0.04
    s.contact_abort_enabled = True
    return s


def names(s):
    return [c[0] for c in s.calls]


def test_forced_timeout_does_not_advance():
    s = seq(abort=True)
    s._cycle_fsm()
    assert "advance" not in names(s)
    assert "verify_distance" not in names(s)
    assert ("retreat", "timeout_retreat") in s.calls
    err = [m for lvl, m in s.log.lines if lvl == "error"]
    assert any("no advance" in m and "servo_timeout_s 5.0" in m and "converged=False" in m
               for m in err), err


def test_the_fine_approach_reports_timeout_with_its_numbers():
    s = seq(abort=True)
    ok, why = s._fine_approach_ibvs(np.array([0.312, -0.011, 0.026]))
    assert not ok
    assert why.startswith("approach_timeout") and "'timeout'" in why
    assert s.t >= s.servo_timeout              # it really waited the timeout out


def test_legacy_flag_keeps_the_former_advance():
    """approach_timeout_abort:=false reproduces defect #2 for ablations."""
    s = seq(abort=False)
    s._cycle_fsm()
    assert "verify_distance" in names(s)
    assert "advance" in names(s)


def test_a_converged_approach_still_advances():
    s = seq(abort=True)
    s.converged = True
    s.ap = NS(tick=lambda now: None, locked=1, loss=0, detect=lambda now: None,
              go=lambda *a: None, latest=NS(targets={1: {}}))
    s._cycle_fsm()
    assert "advance" in names(s)
