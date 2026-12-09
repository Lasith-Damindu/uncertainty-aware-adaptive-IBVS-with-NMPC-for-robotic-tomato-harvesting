"""One source per constant (readiness T1.6): joint limits and the fruit-size prior."""
import os
import shutil
import subprocess

import numpy as np
import pytest
import yaml

from visual_servo_core import cultivar, urdf_limits
from visual_servo_core import vs_common as V

#: the hand copy vs_common carried before T1.6 (old value, kept to record it)
OLD_URDF_LIMITS = [[-2.2321, 1.9841], [-3.1416, 0.0], [0.0, 2.9322],
                   [-1.4923, 1.8064], [-1.0210, 1.1780]]


def test_urdf_limits_are_read_not_copied():
    assert np.allclose(V.URDF_LIMITS, urdf_limits.bounds(V.JOINT_ORDER))
    # same arm as before, to the 4-decimal rounding of the old copy
    assert np.allclose(V.URDF_LIMITS, OLD_URDF_LIMITS, atol=1e-4)


def test_effective_limits_unchanged_planner_bounds_kept():
    deg = np.round(np.degrees(V.LIMITS), 1).tolist()
    assert deg == [[-90.0, 90.0], [-135.0, 0.0], [0.0, 168.0], [-85.5, 90.0], [-58.5, 67.5]]


@pytest.mark.skipif(shutil.which("xacro") is None, reason="xacro not on PATH")
def test_reader_agrees_with_the_expanded_robot_description(tmp_path):
    """The light reader must give what xacro + joint_spec give at runtime."""
    from visual_servo_core import joint_spec
    out = subprocess.run(["xacro", urdf_limits.xacro_path()], capture_output=True,
                         cwd=str(tmp_path), timeout=120)
    if out.returncode != 0:
        pytest.skip("xacro failed: %s" % out.stderr.decode()[-200:])
    expanded = np.asarray(joint_spec.parse_urdf_limits(out.stdout.decode(), V.JOINT_ORDER))
    assert np.allclose(expanded, V.URDF_LIMITS, atol=1e-9)


def test_unreadable_limit_fails_loudly(tmp_path):
    p = tmp_path / "arm.urdf.xacro"
    p.write_text('<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="r">'
                 '<joint name="j" type="revolute"><limit lower="${nope}" upper="1" '
                 'velocity="1" effort="1"/></joint></robot>')
    with pytest.raises(ValueError, match="nope"):
        urdf_limits.bounds(["j"], str(p))


def test_fruit_prior_is_the_cultivar():
    bio = yaml.safe_load(open(cultivar._share(*cultivar.BIOPHYSICS)))
    assert cultivar.fruit_radius_m() == pytest.approx(0.5 * bio["cultivars"]["bathiya"]["d_eq_mm"] * 1e-3)
    assert cultivar.fruit_radius_m() == pytest.approx(0.02735)


def test_stale_anchor_meta_is_refused(tmp_path):
    doc = yaml.safe_load(open(cultivar._share(*cultivar.ANCHORS)))
    doc["meta"]["fruit_radius_m"] = 0.020                # the old literal
    p = tmp_path / "anchors.yaml"
    p.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="stale anchor meta"):
        cultivar.fruit_radius_m(str(p))


def test_finger_effort_limit_is_5N_and_the_arg_restores_6(tmp_path):
    """Readiness T2.4 (user decision 2026-10-29): the finger actuator limit is
    5.0 N so the pad force stays under the 6 N safe grip force."""
    assert urdf_limits.joint_limits()["gripper"]["effort"] == pytest.approx(5.0)
    if shutil.which("xacro") is None:
        pytest.skip("xacro not on PATH")
    out = subprocess.run(["xacro", urdf_limits.xacro_path(), "grip_force_max_n:=6.0"],
                         capture_output=True, cwd=str(tmp_path), timeout=120)
    assert out.returncode == 0, out.stderr.decode()[-200:]
    import xml.etree.ElementTree as ET
    j = next(j for j in ET.fromstring(out.stdout).iter("joint") if j.get("name") == "gripper")
    assert float(j.find("limit").get("effort")) == pytest.approx(6.0)


def test_pedicel_lever_matches_every_anchor_the_generator_wrote():
    """T3.5: the bend-and-pull pivot prior uses the generator's own formula."""
    doc = yaml.safe_load(open(cultivar._share(*cultivar.ANCHORS)))
    anchors = doc["fruit_anchors"]
    assert anchors
    for a in anchors:
        assert cultivar.pedicel_lever_m(a["radius_m"]) == pytest.approx(
            abs(a["offset"][2]), abs=5e-6), a["name"]   # 6-decimal rounding of both


def test_detach_bend_is_the_bending_limit_over_the_knuckle_stiffness():
    meta = yaml.safe_load(open(cultivar._share(*cultivar.ANCHORS)))["meta"]
    assert cultivar.detach_bend_rad() == pytest.approx(
        meta["detach_bending_moment_Nm"] / meta["k_knuckle_Nm_per_rad"], abs=1e-3)
    assert np.degrees(cultivar.detach_bend_rad()) == pytest.approx(31.8, abs=0.1)
