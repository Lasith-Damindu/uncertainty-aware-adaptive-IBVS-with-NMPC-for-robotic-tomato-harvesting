"""Unit tests for the fruit layer core (fruit_model): table, generator,
contact, damage and grip-force formulas. No ROS, no simulator."""
from pathlib import Path
import math
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ua_ibvs_sim import fruit_model as M  # noqa: E402

BIO = (Path(__file__).resolve().parents[2] / "tomato_plantation_description"
       / "config" / "tomato_biophysics.yaml")
XACRO = (Path(__file__).resolve().parents[2] / "potato_arm_description"
         / "urdf" / "potato_arm.urdf.xacro")


@pytest.fixture(scope="module")
def table():
    return M.load_table(str(BIO))


def test_table_loads_with_all_stages_and_sources(table):
    fh = table["fruit_handling"]
    for s in M.STAGES:
        assert s in fh["colour_cielab"]["hue_deg_mean"]
        assert s in fh["usda_red_fraction"]
    assert set(fh["sources"]) >= {"lopez_camelo_2004", "saad_2016", "ince_2016", "zhou_2022"}


def test_stage_hue_decreases_with_ripeness(table):
    hues = [table["fruit_handling"]["colour_cielab"]["hue_deg_mean"][s] for s in M.STAGES]
    assert all(a > b for a, b in zip(hues, hues[1:]))


def test_every_stage_has_a_distinct_rendered_colour(table):
    rgbs = [M.lab_to_srgb(*M.stage_lab(table, s)) for s in M.STAGES]
    for i in range(len(rgbs)):
        for j in range(i + 1, len(rgbs)):
            assert np.linalg.norm(np.subtract(rgbs[i], rgbs[j])) > 0.01, (M.STAGES[i], M.STAGES[j])


@pytest.mark.parametrize("lab", [(41.6, 15.3, 25.7), (73.9, -11.6, 26.9), (50.0, 0.0, 0.0)])
def test_cielab_round_trip(lab):
    back = M.srgb_to_lab(M.lab_to_srgb(*lab))
    assert np.allclose(back, lab, atol=0.05)


def test_generator_is_reproducible(table):
    a = M.sample_batch(table, 42, 3, ["cherry", "truss_tov"], ["green", "red"])
    b = M.sample_batch(table, 42, 3, ["cherry", "truss_tov"], ["green", "red"])
    assert [x.as_dict() for x in a] == [x.as_dict() for x in b]
    c = M.sample_batch(table, 43, 3, ["cherry", "truss_tov"], ["green", "red"])
    assert [x.r_equatorial_m for x in a] != [x.r_equatorial_m for x in c]


@pytest.mark.parametrize("cultivar", ["cherry", "grape", "truss_tov", "round", "beefsteak"])
def test_generator_respects_size_range_and_volume(table, cultivar):
    cv = table["cultivars"][cultivar]
    rng = np.random.default_rng(0)
    for _ in range(200):
        f = M.sample_fruit(table, rng, "x", cultivar, "red")
        a, c = f.r_equatorial_m, f.r_polar_m
        d_eq = 2e3 * (a * a * c) ** (1 / 3)
        assert abs(d_eq - cv["d_eq_mm"]) <= 3 * cv["d_eq_sd_mm"] + 1e-9
        assert c / a == pytest.approx(cv["polar_ratio"])
        rho = table["ripeness_stages"]["red"]["rho"]
        assert f.mass_kg == pytest.approx(rho * 4 / 3 * math.pi * a * a * c)


def test_colour_jitter_stays_in_source_ranges(table):
    rng = np.random.default_rng(1)
    cc = table["fruit_handling"]["colour_cielab"]
    for s in M.STAGES:
        for _ in range(50):
            L, A, B = M.srgb_to_lab(M.sample_fruit(table, rng, "x", "cherry", s).rgb)
            lo, hi = cc["L_range"][s]
            assert lo - 1.0 <= L <= hi + 1.0   # 1 dE of sRGB quantisation/clipping


def test_wet_friction_uses_prior_and_says_so(table):
    dry, src_d = M.friction(table, "rubber", False)
    wet, src_w = M.friction(table, "rubber", True)
    assert wet == pytest.approx(dry * table["fruit_handling"]["friction"]["wet_factor_prior"])
    assert "UNVERIFIED" in src_w and "UNVERIFIED" not in src_d


def test_unverified_pad_material_refuses(table):
    with pytest.raises(ValueError):
        M.friction(table, "rigid_plastic", False)


def test_jaw_span_from_xacro_matches_property_derivation():
    span = M.jaw_span_from_xacro_text(XACRO.read_text())
    assert span == pytest.approx(0.081 - 0.006)


def test_scope_option_c(table):
    span = M.jaw_span_from_xacro_text(XACRO.read_text())
    assert M.in_scope(table, "cherry", span)[0]
    assert M.in_scope(table, "truss_tov", span)[0]
    assert not M.in_scope(table, "beefsteak", span)[0]


def test_hertz_matches_closed_form_for_a_sphere(table):
    f = M.spec_from_anchor(table, "x", "truss_tov", 0.03, 0.12, "red")
    F = 1.5
    Es = f.E_Pa / (1 - f.nu ** 2)
    a = (3 * F * 0.03 / (4 * Es)) ** (1 / 3)
    c = M.hertz_pad_contact(F, f, pad_width_m=1.0)
    assert c.a_m == pytest.approx(a)
    assert c.p_peak_Pa == pytest.approx(3 * F / (2 * math.pi * a * a))
    assert not c.truncated


def test_narrow_pad_truncates_and_raises_pressure(table):
    f = M.spec_from_anchor(table, "x", "truss_tov", 0.03, 0.12, "red")
    wide = M.hertz_pad_contact(6.0, f, 1.0)
    narrow = M.hertz_pad_contact(6.0, f, 0.004)
    assert narrow.truncated and narrow.area_m2 < wide.area_m2
    assert narrow.p_peak_Pa > wide.p_peak_Pa


def test_damage_fires_at_threshold_once(table):
    f = M.spec_from_anchor(table, "x", "truss_tov", 0.03, 0.12, "red")
    dm = M.DamageModel(f, 0.008)
    F_bruise = M.force_ceiling(f, 0.008, margin=1.0)
    _, ev = dm.update(0.0, "left", 0.99 * F_bruise)
    assert ev == [] and not dm.bruised
    _, ev = dm.update(0.1, "left", 1.01 * F_bruise)
    assert [e.kind for e in ev] == ["BRUISED"] and ev[0].value > ev[0].threshold
    _, ev = dm.update(0.2, "left", 1.2 * F_bruise)
    assert ev == []                                   # once per finger
    _, ev = dm.update(0.3, "left", 1.01 * f.F_crush_N)
    assert [e.kind for e in ev] == ["CRUSHED"] and dm.crushed
    assert dm.peak["left"]["force_N"] == pytest.approx(1.01 * f.F_crush_N)


def test_damage_thresholds_soften_with_ripeness(table):
    F = [M.damage_thresholds(table, "truss_tov", s)[0] for s in M.STAGES]
    p = [M.damage_thresholds(table, "truss_tov", s)[1] for s in M.STAGES]
    assert all(a >= b for a, b in zip(F, F[1:]))
    assert all(a >= b for a, b in zip(p, p[1:]))


def test_required_grip_force_formula():
    # 0.1 kg, mu 0.5, 3 m/s^2, SF 1.5, two pads: 1.5*0.1*(g+3)/(2*0.5)
    assert M.required_grip_force(0.1, 0.5, 3.0, 1.5) == pytest.approx(
        1.5 * 0.1 * (9.80665 + 3.0) / 1.0)


def test_force_ceiling_is_below_both_limits(table):
    rng = np.random.default_rng(3)
    for s in M.STAGES:
        f = M.sample_fruit(table, rng, "x", "truss_tov", s)
        F = M.force_ceiling(f, 0.008, margin=1.0)
        assert F <= f.F_crush_N + 1e-9
        assert M.hertz_pad_contact(F, f, 0.008).p_peak_Pa <= f.p_bruise_Pa * (1 + 1e-6)


def test_fruit_sdf_is_wellformed(table):
    import xml.etree.ElementTree as ET
    f = M.sample_fruit(table, np.random.default_rng(0), "fruit_t", "truss_tov", "pink", wet=True)
    root = ET.fromstring(M.fruit_sdf(f))
    assert float(root.find(".//collision//radius").text) == pytest.approx(f.r_equatorial_m)
    assert float(root.find(".//collision//mu").text) == pytest.approx(f.mu)


def _meas_rows(mat, cond, stage, angles):
    return [dict(material=mat, condition=cond, stage=stage, slip_angle_deg=str(a))
            for a in angles]


def test_friction_from_csv_is_tan_of_the_slip_angle():
    m = M.friction_from_csv(_meas_rows("rubber", "wet", "red", [20, 20, 20, 20, 20]))
    e = m["rubber"]["wet"]["red"]
    assert e["mu"] == pytest.approx(np.tan(np.radians(20)), abs=1e-4)
    assert e["n"] == 5 and e["sd"] == 0 and e["source"] == "measured"


def test_friction_loader_refuses_too_few_repeats_and_bad_angles():
    with pytest.raises(ValueError):
        M.friction_from_csv(_meas_rows("rubber", "wet", "red", [20, 21, 22, 23]))
    with pytest.raises(ValueError):
        M.friction_from_csv(_meas_rows("rubber", "wet", "red", [20, 21, 22, 23, 95]))


def test_measured_friction_replaces_the_prior_and_the_flag_restores_it(table):
    import copy
    t = copy.deepcopy(table)
    fr = t["fruit_handling"]["friction"]
    fr["measured"] = M.friction_from_csv(
        _meas_rows("rubber", "wet", "red", [15] * 5) + _meas_rows("rubber", "wet", "pink", [25] * 5))
    fr["use_measured"] = True
    red, src = M.friction(t, "rubber", True, "red")
    assert red == pytest.approx(np.tan(np.radians(15)), abs=1e-4) and "measured" in src
    # planner (no stage) and an unmeasured stage: the minimum over measured stages
    assert M.friction(t, "rubber", True)[0] == pytest.approx(red)
    assert M.friction(t, "rubber", True, "green")[0] == pytest.approx(red)
    # dry was not measured: literature value as before
    assert M.friction(t, "rubber", False)[0] == pytest.approx(0.68)
    fr["use_measured"] = False
    w, src = M.friction(t, "rubber", True, "red")
    assert w == pytest.approx(0.68 * fr["wet_factor_prior"]) and "UNVERIFIED" in src


def test_measured_friction_block_round_trips_through_the_yaml():
    text = BIO.read_text()
    m = M.friction_from_csv(_meas_rows("silicone_dragon_skin_30", "wet", "red", [30] * 5))
    out = M.write_measured_friction(text, m)
    t = yaml.safe_load(out)
    e = t["fruit_handling"]["friction"]["measured"]["silicone_dragon_skin_30"]["wet"]["red"]
    assert e["mu"] == pytest.approx(np.tan(np.radians(30)), abs=1e-4)
    assert out.replace(out[out.find(M.MEASURED_BEGIN):out.find(M.MEASURED_END)], "") == \
        text.replace(text[text.find(M.MEASURED_BEGIN):text.find(M.MEASURED_END)], "")


def test_size_grid_snaps_the_same_draw(table):
    a = M.sample_fruit(table, np.random.default_rng(3), "x", "truss_tov", "red")
    b = M.sample_fruit(table, np.random.default_rng(3), "x", "truss_tov", "red", d_step_mm=1.0)
    d = lambda s: 2e3 * (s.r_equatorial_m ** 2 * s.r_polar_m) ** (1 / 3)  # noqa: E731
    mean = table["cultivars"]["truss_tov"]["d_eq_mm"]
    assert abs(d(b) - d(a)) <= 0.5 + 1e-9
    assert (d(b) - mean) == pytest.approx(round(d(b) - mean))
    assert b.rgb == a.rgb                   # rng stream unchanged: same colour draw
