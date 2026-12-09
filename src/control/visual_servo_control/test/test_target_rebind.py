"""D-72: the locked target follows a restarted track of the same fruit."""
import types

import numpy as np

from visual_servo_control.active_search_runtime import ActiveSearchRuntime


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, s, **_):
        self.lines.append(s)


def _det(u, v, r, xyz=None):
    return {"u_center": u, "v_center": v, "u_min": u - r, "u_max": u + r,
            "table_frame_valid": xyz is not None,
            "table_x_m": (xyz or [np.nan] * 3)[0], "table_y_m": (xyz or [np.nan] * 3)[1],
            "table_z_m": (xyz or [np.nan] * 3)[2]}


def _node(locked=10, xyz=(0.3, 0.0, 0.02), uv=(330.0, 266.0, 30.0)):
    n = types.SimpleNamespace()
    n.target_rebind = True
    n.view_reacquire_gate_m = 0.03
    n.ap = types.SimpleNamespace(locked=locked, locked_seen=None)
    n._current_target = locked
    n._last_target_xyz = None if xyz is None else np.array(xyz)
    n._last_target_uv = uv
    log = _Log()
    n.get_logger = lambda: log
    n._get_detection_attr = lambda d, k, default=None: ActiveSearchRuntime._get_detection_attr(n, d, k, default)
    return n, log


def _frame(targets):
    return types.SimpleNamespace(stamp=1.0, targets={k: {"detection": v} for k, v in targets.items()})


def test_rebinds_within_3d_gate():
    n, log = _node()
    ActiveSearchRuntime._rebind_locked(n, _frame({17: _det(331, 267, 32, [0.31, 0.0, 0.02]),
                                                  3: _det(100, 100, 30, [0.5, 0.2, 0.1])}))
    assert n.ap.locked == 17 and n._current_target == 17
    assert "re-bound" in log.lines[0]


def test_no_rebind_outside_gate():
    n, _ = _node()
    ActiveSearchRuntime._rebind_locked(n, _frame({17: _det(331, 267, 32, [0.36, 0.0, 0.02])}))
    assert n.ap.locked == 10


def test_pixel_fallback_without_depth():
    n, _ = _node(xyz=None)
    ActiveSearchRuntime._rebind_locked(n, _frame({17: _det(340, 270, 32)}))
    assert n.ap.locked == 17
    n2, _ = _node(xyz=None)
    ActiveSearchRuntime._rebind_locked(n2, _frame({17: _det(400, 270, 32)}))
    assert n2.ap.locked == 10


def test_off_or_present_is_untouched():
    n, _ = _node()
    n.target_rebind = False
    ActiveSearchRuntime._rebind_locked(n, _frame({17: _det(331, 267, 32, [0.3, 0.0, 0.02])}))
    assert n.ap.locked == 10
    n2, _ = _node()
    ActiveSearchRuntime._rebind_locked(n2, _frame({10: _det(331, 267, 32, [0.3, 0.0, 0.02]),
                                                   17: _det(331, 267, 32, [0.3, 0.0, 0.02])}))
    assert n2.ap.locked == 10
