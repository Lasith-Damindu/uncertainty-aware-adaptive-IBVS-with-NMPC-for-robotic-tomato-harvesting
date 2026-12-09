"""make_aoc_plant --cultivar (v6 step H plant-model validation): another
cultivar's fruit and pedicel mechanics on the same plant; the default build
is unchanged (checked byte-for-byte by regenerating, not here)."""
import importlib.util
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "make_aoc_plant", os.path.join(HERE, "..", "scripts", "make_aoc_plant.py"))
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
BIO = yaml.safe_load(open(G.BIO))


def test_truss_fruit_take_the_cultivar_size_mass_and_any_stage():
    kept = [dict(name="fruit_%02d" % i, id="p00_t00_f%02d" % i, link="x", offset=[0, 0, -0.04],
                 radius_m=0.027, diameter_mm=54.0, mass_kg=0.08, ripeness="red", mu=0.68)
            for i in range(40)]
    out = G.resample_truss_fruit(kept, BIO, "cherry", "bathiya", 3)
    cv = BIO["cultivars"]["cherry"]
    assert all(abs(e["diameter_mm"] - cv["d_eq_mm"]) < 5 * cv["d_eq_sd_mm"] for e in out)
    assert all(e["mass_kg"] < 0.03 for e in out)
    assert len({e["ripeness"] for e in out}) >= 5
    assert [e["id"] for e in out] == [e["id"] for e in kept]
    assert out == G.resample_truss_fruit(kept, BIO, "cherry", "bathiya", 3)   # seeded


def test_cultivar_springs_replace_only_pedicel_and_knuckle_mechanics():
    j = ['<joint name="s_pj1" type="revolute"><axis><limit><effort>0.3</effort></limit>'
         '<dynamics><spring_stiffness>0.02</spring_stiffness></dynamics></axis></joint>',
         '<joint name="s_abscission_x" type="revolute"><axis><limit><effort>0.09</effort>'
         '</limit><dynamics><spring_stiffness>0.17</spring_stiffness></dynamics></axis></joint>',
         '<joint name="world_joint" type="fixed"/>']
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    import derive_pedicel_meta as D
    m = D.derive(BIO, "truss_tov", 0.05)
    out = G.cultivar_springs(j, BIO, "truss_tov")
    assert "%.9f" % m["k_pj_Nm_per_rad"] in out[0] and "<effort>0.3<" in out[0]
    assert "%.9f" % m["k_knuckle_Nm_per_rad"] in out[1]
    assert "%.9f" % m["detach_bending_moment_Nm"] in out[1]
    assert out[2] == j[2]


def test_pedicel_dampers_are_sized_for_their_own_fruit():
    """v6 step 1: c = 2*zeta*sqrt(k_eff*J) per joint, J = m(L^2 + 0.4 r^2) and
    k_eff = k + m g L, with L from the chain (L1 above the knuckle for pj)."""
    import math

    def joint(name, k, pose="0 0 0 0 0 0"):
        return ('<joint name="%s" type="revolute"><pose relative_to="x">%s</pose><axis>'
                '<dynamics><damping>1e-05</damping><spring_stiffness>%s</spring_stiffness>'
                '</dynamics></axis></joint>' % (name, pose, k))
    j = [joint("s_pj1", 0.02), joint("s_abscission_x", 0.17, "0 0 -0.014 0 0 0"),
         '<joint name="world_joint" type="fixed"/>']
    kept = [dict(id="s", mass_kg=0.1, radius_m=0.03, offset=[0, 0, -0.04])]
    out, rows = G.pedicel_damping(j, kept, 0.08)
    for (sid, kind, c, was), k, L in zip(rows, (0.02, 0.17), (0.054, 0.04)):
        J, ke = 0.1 * (L * L + 0.4 * 0.03 ** 2), k + 0.1 * 9.81 * L
        assert math.isclose(c, 2 * 0.08 * math.sqrt(ke * J), rel_tol=1e-9)
        assert math.isclose(was, 1e-05 / (2 * math.sqrt(ke * J)), rel_tol=1e-9)
        assert "<damping>%.9g<" % c in out[0 if kind == "pj1" else 1]
    assert out[2] == j[2]


def test_biophysics_carries_a_sourced_pedicel_damping_ratio():
    z = BIO["pedicel"]["damping_ratio"]
    assert 0.04 <= z <= 0.08          # the cited analogue range (see the YAML)
    text = open(G.BIO).read()
    assert "doi:10.1590/0103-8478cr20160289" in text and "S0168-1923(03)00140-0" in text


def _site_links(sid, shell):
    chain = ['<link name="%s_%s"><inertial><mass>0.0005</mass></inertial></link>' % (sid, n)
             for n in G.CHAIN_LINKS]
    if shell:
        chain += ['<link name="%s_n00%s"><inertial><mass>0.0026</mass></inertial>'
                  '<collision><geometry><sphere><radius>0.011</radius></sphere></geometry>'
                  '</collision></link>' % (sid, sfx) for sfx in ("_a1", "_a2", "")]
    return chain


def test_fruit_shells_are_dropped_and_their_joints_with_them():
    links = _site_links("p00_t00_f00", True) + _site_links("p00_t00_f01", False)
    joints = ['<joint name="p00_t00_f00_n00_t1" type="prismatic"/>',
              '<joint name="p00_t00_f00_n00_r" type="prismatic"/>',
              '<joint name="p00_t00_f00_abscission_x" type="revolute"/>']
    keep_l, keep_j = G.drop_fruit_shells(links, joints)
    assert len(keep_l) == 8 and not any("_n00" in l for l in keep_l)
    assert keep_j == joints[2:]


def test_fruit_body_audit_fails_on_a_shell_or_a_mass_off_the_cultivar():
    """It must be able to fail for each reason it tests (v6 step 1)."""
    import pytest
    cv = BIO["cultivars"]["cherry"]
    d = cv["d_eq_mm"]
    e = dict(id="p00_t00_f00", diameter_mm=d, radius_m=d / 2000.0,
             mass_kg=cv["mass_g"] * 1e-3)
    G.audit_fruit_bodies(_site_links("p00_t00_f00", False), [e], BIO, "cherry")   # passes
    with pytest.raises(SystemExit, match="plant-side link"):
        G.audit_fruit_bodies(_site_links("p00_t00_f00", True), [e], BIO, "cherry")
    with pytest.raises(SystemExit, match="mass"):
        G.audit_fruit_bodies(_site_links("p00_t00_f00", False),
                             [dict(e, mass_kg=1.3 * e["mass_kg"])], BIO, "cherry")
    with pytest.raises(SystemExit, match="radius"):
        G.audit_fruit_bodies(_site_links("p00_t00_f00", False),
                             [dict(e, radius_m=0.03)], BIO, "cherry")
    G.audit_fruit_bodies(_site_links("p00_t00_f00", True), [e], BIO, "cherry", strict=False)
