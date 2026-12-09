"""The servo's feature-loss guard and camera-velocity saturation (readiness T2.2)."""
import ast
from pathlib import Path

import numpy as np
import pytest

from visual_servo_control import image_guards as IG
from visual_servo_control import params as P

W, H = 640.0, 400.0          # Gemini 305 colour stream (camera_info 640x400)


def test_feature_far_from_the_edge_keeps_the_gain():
    assert IG.feature_guard_factor(320, 200, W, H, 20.0, 0.5) == (1.0, 200.0)


def test_feature_near_an_edge_backs_the_gain_off():
    f, m = IG.feature_guard_factor(630, 200, W, H, 20.0, 0.5)
    assert f == 0.5 and m == pytest.approx(10.0)
    f, m = IG.feature_guard_factor(320, 5, W, H, 20.0, 0.5)
    assert f == 0.5 and m == pytest.approx(5.0)


def test_fast_image_motion_is_saturated_to_the_limit():
    Js = np.zeros((3, 5)); Js[0, 0] = 400.0          # 400 px per rad of base_z
    dq = np.array([0.1, 0, 0, 0, 0])                 # 0.1 rad in 0.1 s -> 400 px/s
    s, v = IG.camera_velocity_scale(Js, dq, 0.1, 200.0)
    assert v == pytest.approx(400.0) and s == pytest.approx(0.5)
    assert np.linalg.norm((Js @ (dq * s))[:2] / 0.1) == pytest.approx(200.0)


def test_slow_image_motion_is_untouched():
    Js = np.zeros((3, 5)); Js[1, 1] = 100.0
    assert IG.camera_velocity_scale(Js, np.array([0, 0.01, 0, 0, 0]), 0.1, 200.0)[0] == 1.0


def test_guards_are_on_by_default_and_their_parameters_are_mapped():
    """Defect #3: the three parameters were declared but not in ATTR, so the
    attributes stayed None and both guards were dead."""
    assert P.SPEC["image_guards"][1] is True
    for name in ("feature_margin_px", "feature_backoff_gain", "camera_v_max_px_s", "image_guards"):
        assert P.ATTR[name] == name


def test_saturation_acts_on_the_final_step_not_before_it_exists():
    """The saturation used to sit above `dq = -lam_eff * ...`: enabling it would
    have raised UnboundLocalError on the first tick."""
    src = Path(__file__).resolve().parents[1] / "visual_servo_control" / "ibvs_node.py"
    tick = next(f for f in ast.walk(ast.parse(src.read_text()))
                if isinstance(f, ast.FunctionDef) and f.name == "_tick")
    lines = {}
    for node in ast.walk(tick):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            lines.setdefault(node.func.attr, []).append(node.lineno)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "dq" for t in node.targets):
            lines.setdefault("dq=", []).append(node.lineno)
    assert min(lines["camera_velocity_scale"]) > min(lines["dq="])
    assert min(lines["camera_velocity_scale"]) < min(lines["safe_step"])
    assert min(lines["feature_guard_factor"]) < min(lines["dq="])
