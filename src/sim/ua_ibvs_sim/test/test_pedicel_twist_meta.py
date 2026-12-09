"""The twist limit has one source (readiness T1.6, user decision 2026-10-29)."""
import importlib.util
import os

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)


def _derive_module():
    spec = importlib.util.spec_from_file_location(
        "derive_pedicel_meta", os.path.join(PKG, "scripts", "derive_pedicel_meta.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_twist_is_transferred_like_bending():
    m = _derive_module()
    bio = yaml.safe_load(open(m.BIO))
    out = m.derive(bio, "bathiya", 0.03)
    pdc = bio["pedicel"]
    # the same (d/d_ref)^3 scale for both moments (generate_plantation.detach_moments)
    assert out["detach_twist_moment_Nm"] / pdc["detach_twist_moment_Nm"] == pytest.approx(
        out["detach_bending_moment_Nm"] / pdc["detach_bending_moment_Nm"], rel=1e-4)
    assert out["detach_twist_moment_Nm"] == pytest.approx(0.0603, abs=1e-4)


@pytest.mark.parametrize("table", ["fruit_anchors.yaml", "fruit_anchors_aoc.yaml"])
def test_anchor_tables_carry_the_derived_twist(table):
    meta = yaml.safe_load(open(os.path.join(PKG, "config", table)))["meta"]
    assert meta["detach_twist_moment_Nm"] == pytest.approx(0.060293, abs=1e-6)


def test_fruit_physics_holds_no_copy():
    phys = yaml.safe_load(open(os.path.join(PKG, "config", "fruit_physics.yaml")))
    flat = str(phys)
    assert "torsional_limit_nm" not in flat and "restitution" not in flat


def test_regeneration_is_idempotent(tmp_path):
    """Re-running the script must not stack another copy of its header."""
    m = _derive_module()
    src = os.path.join(PKG, "config", "fruit_anchors.yaml")
    p = tmp_path / "a.yaml"
    p.write_text(open(src).read())
    import sys
    for _ in range(2):
        argv, sys.argv = sys.argv, ["x", "--anchors", str(p), "--cultivar", "bathiya"]
        try:
            m.main()
        finally:
            sys.argv = argv
    assert p.read_text() == open(src).read()
