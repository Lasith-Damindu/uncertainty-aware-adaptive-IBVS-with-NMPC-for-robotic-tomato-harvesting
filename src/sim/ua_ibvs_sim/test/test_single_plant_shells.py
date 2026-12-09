"""make_single_plant --fruit-shell (v6 step 1, user decision 2026-10-28): the
installed single_plant carries no leftover fruit shells and passes the same
fruit-body audit as the generated plants; the drop removes the shell elements
whole and leaves every other byte alone."""
import importlib.util
import os

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location(
    "make_single_plant", os.path.join(PKG, "scripts", "make_single_plant.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

SDF = os.path.join(PKG, "models", "single_plant", "model.sdf")
ANCHORS = yaml.safe_load(open(os.path.join(PKG, "config", "fruit_anchors.yaml")))


def shell(name, kind="link", radius="0.011"):
    if kind == "joint":
        return ('\n    <joint name="%s" type="prismatic">\n      <parent>x</parent>\n'
                '    </joint>' % name)
    return ('\n    <link name="%s">\n      <inertial><mass>0.0025</mass></inertial>\n'
            '      <collision name="%s_collision"><geometry><sphere><radius>%s</radius>'
            '</sphere></geometry></collision>\n    </link>' % (name, name, radius))


def test_drop_removes_whole_shell_elements_and_nothing_else():
    keep = ('<model name="single_plant">'
            '\n    <link name="p00_t01_f00_ped2">\n      <mass>0.001</mass>\n    </link>'
            '\n    <joint name="p00_t01_f00_pj1" type="revolute">\n    </joint>'
            '\n    <link name="p00_t01_n00">\n    </link>')        # truss, not a fruit site
    shells = [shell("p00_t01_f00_n00_t1", "joint"), shell("p00_t01_f00_n00_a1"),
              shell("p00_t01_f00_n00_t2", "joint"), shell("p00_t01_f00_n00_a2"),
              shell("p00_t01_f00_n00_r", "joint"), shell("p00_t01_f00_n00"),
              shell("p00_t02_f03_n17")]
    text = keep[:27] + "".join(shells[:4]) + keep[27:] + "".join(shells[4:]) + "\n</model>"
    out, n = S.drop_fruit_shells_text(text)
    assert n == len(shells)
    assert out == keep + "\n</model>"


def test_installed_single_plant_has_no_shells_and_passes_the_fruit_body_audit():
    text = open(SDF).read()
    assert S.SHELL_BLOCK.search(text) is None
    S.audit_scaffold(text, ANCHORS["fruit_anchors"], ANCHORS["meta"]["cultivar"], strict=True)


def test_the_audit_refuses_a_shell_put_back():
    text = open(SDF).read()
    fid = ANCHORS["fruit_anchors"][0]["id"]
    at = text.index("</model>")
    bad = text[:at] + shell(fid + "_n00") + "\n  " + text[at:]
    with pytest.raises(SystemExit, match=fid):
        S.audit_scaffold(bad, ANCHORS["fruit_anchors"], ANCHORS["meta"]["cultivar"], strict=True)
