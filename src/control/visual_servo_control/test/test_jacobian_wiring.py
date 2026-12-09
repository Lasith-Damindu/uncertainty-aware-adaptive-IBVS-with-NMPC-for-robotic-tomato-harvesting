"""ibvs_node's online-Jacobian wiring, tested without ROS.

The method is lifted out of the node with ast (as test_home_controller_poll
does), so this exercises the code that runs, not a copy of it. What is
checked is the PAIRING: an update is taken only between two consecutive
commanded frames on the same target and the same range feature, and anything
else resets or skips instead of pairing a joint step with the wrong error.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from visual_servo_core.jacobian_estimator import JacobianEstimator


def _node(mode="broyden"):
    path = Path(__file__).resolve().parents[1] / "visual_servo_control/ibvs_node.py"
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "IBVS")
    methods = [m for m in cls.body
               if isinstance(m, ast.FunctionDef) and m.name == "_jacobian_update"]
    assert methods, "ibvs_node.IBVS._jacobian_update not found"
    mod = ast.Module(body=[ast.ClassDef(name="N", bases=[], keywords=[],
                                        body=methods, decorator_list=[])],
                     type_ignores=[])
    ns = {"np": np}
    exec(compile(ast.fix_missing_locations(mod), str(path), "exec"), ns)
    node = ns["N"]()
    node.jest = JacobianEstimator(mode=mode, alpha=1.0, eps=1e-12,
                                  innovation_max=1e9, beta_reset=1e9)
    node.logs = []
    log = lambda *a, **k: node.logs.append(a[0])
    node.get_logger = lambda: NS(info=log, warn=log, debug=log)
    node._jest_prev = None
    node._ctrl_frame = 0
    node.target_id = 3
    node.q = np.zeros(5)
    node.last_dt = 0.1
    return node


J_AN = np.array([[400.0, -120.0, 60.0, 30.0, 0.0],
                 [50.0, 380.0, -200.0, 90.0, 20.0],
                 [10.0, -40.0, 150.0, -60.0, 5.0]])
J_TRUE = 0.8 * J_AN


def _commanded_frame(node, e, mode=None, ff=None):
    """What _tick stores after publishing a command."""
    node._jest_prev = (node._ctrl_frame, np.array(e, float), node.q.copy(),
                       J_AN.copy(), node.target_id, mode,
                       None if ff is None else np.array(ff, float))


def test_consecutive_frames_produce_a_secant_update():
    n = _node()
    n._ctrl_frame = 1
    _commanded_frame(n, [20.0, -10.0, 4.0])
    dq = np.array([0.01, -0.02, 0.01, 0.0, 0.0])
    n.q = n.q + dq
    n._ctrl_frame = 2
    e_now = np.array([20.0, -10.0, 4.0]) + J_TRUE @ dq
    n._jacobian_update(e_now)
    assert n.jest.n_updates == 1
    np.testing.assert_allclose(n.jest.estimate(J_AN) @ dq, J_TRUE @ dq, rtol=1e-6)


def test_skipped_frame_breaks_the_pair():
    n = _node()
    n._ctrl_frame = 1
    _commanded_frame(n, [20.0, -10.0, 4.0])
    n.q = n.q + 0.01
    n._ctrl_frame = 3                     # frame 2 returned early
    n._jacobian_update(np.array([0.0, 0.0, 0.0]))
    assert n.jest.n_updates == 0 and n.jest.n_skipped == 0


def test_target_switch_resets_instead_of_updating():
    n = _node()
    n._ctrl_frame = 1
    _commanded_frame(n, [20.0, -10.0, 4.0])
    n.jest.D[:] = 1.0                     # pretend something was learnt
    n.target_id = 4
    n._ctrl_frame = 2
    n._jacobian_update(np.array([1.0, 1.0, 1.0]))
    assert not np.any(n.jest.D) and n._jest_prev is None
    assert any("target changed" in m for m in n.logs)


def test_hybrid_range_mode_switch_resets():
    n = _node()
    n._last_mode = "stereo"
    n._ctrl_frame = 1
    _commanded_frame(n, [20.0, -10.0, 4.0], mode="radius")
    n.jest.D[:] = 1.0
    n._ctrl_frame = 2
    n._jacobian_update(np.array([1.0, 1.0, 1.0]))
    assert not np.any(n.jest.D)
    assert any("range feature" in m for m in n.logs)


def test_no_previous_frame_is_a_no_op():
    n = _node()
    n._ctrl_frame = 1
    n._jacobian_update(np.array([1.0, 2.0, 3.0]))
    assert n.jest.n_updates == 0 and n.jest.n_skipped == 0


def test_feedforward_target_motion_is_not_learnt_as_jacobian_error():
    """H2 on: the target's own image velocity is removed from de."""
    n = _node()
    n._ctrl_frame = 1
    ff = [30.0, -15.0, 0.0]                     # px/s, as feedforward_vector gives
    _commanded_frame(n, [20.0, -10.0, 4.0], ff=ff)
    dq = np.array([0.01, -0.02, 0.01, 0.0, 0.0])
    n.q = n.q + dq
    n._ctrl_frame = 2
    e_now = (np.array([20.0, -10.0, 4.0]) + J_TRUE @ dq
             + np.array(ff) * n.last_dt)        # the fruit moved too
    n._jacobian_update(e_now)
    assert n.jest.n_updates == 1
    np.testing.assert_allclose(n.jest.estimate(J_AN) @ dq, J_TRUE @ dq, rtol=1e-6)
