#!/usr/bin/env python3
"""Inject the derived pedicel mechanics into an anchor table. ONE SOURCE.

WHY THIS EXISTS (D-43, step 1d(a)). The pedicel's stiffness was declared TWICE
and independently: the SDF's joint `<spring_stiffness>`, derived by
generate_plantation.py from tomato_biophysics.yaml, and a hand-maintained
`stiffness_n_per_m: 250.0` in ua_ibvs_sim/config/single_plant.yaml that
abscission_node read. They disagreed by 41x. MEASURED on the rig: the lateral
sweep gives 5.96 N/m and the biophysics chain derives 6.13 N/m (1.03x), so the
SDF is right and the 250 was the outlier.

Two numbers for one fact will drift again, so this computes the mechanics from
the biophysics YAML -- the same inputs the SDF generator uses -- and writes them
into the anchor table as a `meta:` block. Consumers read them from there.
Nothing restates them.

  k = E * I / L,  I = pi d^4 / 64          (Euler-Bernoulli)
  truss joint pj1/pj2 : L = pedicel_length
  knuckle             : L = abscission_zone_length      (the ZONE, not the
                                                         pedicel - see D-29)
  twist (T3.5)        : k_t = E I / ((1 + nu)(Lp + Lz)), nu = pedicel.poisson_ratio
  E is pedicel.E_MPa. E_scale is NOT applied: verified by reproducing the
  emitted SDF exactly with the base E.

The linear-equivalent at the fruit uses each anchor's OWN lever, taken from its
`offset`, so a table with mixed fruit sizes gets per-anchor values rather than
one cultivar-average number.

Usage:
    derive_pedicel_meta.py --anchors config/fruit_anchors.yaml --cultivar bathiya
"""
import argparse
import math
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
BIO = os.path.normpath(os.path.join(
    PKG, "..", "tomato_plantation_description", "config", "tomato_biophysics.yaml"))


def derive(bio, cultivar, lever_m):
    """Mechanics for one anchor at its own lever. Returns a dict."""
    pdc = bio["pedicel"]
    cul = bio["cultivars"][cultivar]
    E = pdc["E_MPa"] * 1e6
    d = cul["pedicel_diameter_mm"] * 1e-3
    Lp = cul["pedicel_length_mm"] * 1e-3
    Lz = pdc["abscission_zone_length_mm"] * 1e-3
    az = pdc["abscission_zone_fraction"]
    I = math.pi * d ** 4 / 64.0
    k_pj = E * I / Lp
    k_kn = E * I / Lz
    # pj1 sits one abscission-zone fraction of the pedicel above the knuckle
    L_pj = Lp * az + lever_m
    lin_pj = k_pj / max(L_pj, 1e-9) ** 2
    lin_kn = k_kn / max(lever_m, 1e-9) ** 2
    # failure-stress transfer, same as generate_plantation.detach_moments
    ref = bio["cultivars"][pdc["detach_moment_ref_cultivar"]]
    d_ref = ref["pedicel_diameter_mm"] * 1e-3
    sigma = pdc["detach_bending_moment_Nm"] * 32.0 / (math.pi * d_ref ** 3)
    Mb = sigma * math.pi * d ** 3 / 32.0
    # torsion: same transfer as generate_plantation.detach_moments, whose one
    # scale (d/d_ref)^3 serves both moments. Readiness T1.6 (user decision
    # 2026-10-29): this replaces fruit_physics' unattributed 0.028 N m.
    Mt = pdc["detach_twist_moment_Nm"] * (d / d_ref) ** 3
    # twist (readiness T3.5): G = E/(2(1+nu)), J = 2I, the whole pedicel and
    # the zone twisting in series -> k_t = E I / ((1+nu)(Lp + Lz))
    k_tw = E * I / ((1.0 + pdc["poisson_ratio"]) * (Lp + Lz))
    return dict(k_pj_Nm_per_rad=round(k_pj, 9),
                k_knuckle_Nm_per_rad=round(k_kn, 9),
                k_twist_Nm_per_rad=round(k_tw, 9),
                k_series_N_per_m=round(1.0 / (1.0 / lin_pj + 1.0 / lin_kn), 4),
                detach_bending_moment_Nm=round(Mb, 6),
                detach_twist_moment_Nm=round(Mt, 6),
                detach_force_N=round(Mb / max(lever_m, 1e-9), 4),
                detach_angle_rad=round(Mb / k_kn, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--cultivar", required=True)
    ap.add_argument("--bio", default=BIO)
    a = ap.parse_args()
    bio = yaml.safe_load(open(a.bio))
    if a.cultivar not in bio["cultivars"]:
        sys.exit("cultivar %r not in %s" % (a.cultivar, a.bio))
    doc = yaml.safe_load(open(a.anchors))
    anchors = doc["fruit_anchors"]
    per = [derive(bio, a.cultivar, abs(e["offset"][2])) for e in anchors]
    if not per:
        sys.exit("no anchors in %s" % a.anchors)
    cul = bio["cultivars"][a.cultivar]
    ks = [p["k_series_N_per_m"] for p in per]
    meta = dict(
        cultivar=a.cultivar,
        cultivar_common_name=cul["common_name"],
        fruit_mass_g=cul["mass_g"],
        fruit_d_eq_mm=cul["d_eq_mm"],
        fruit_radius_m=round(0.5 * cul["d_eq_mm"] * 1e-3, 6),
        pedicel_diameter_mm=cul["pedicel_diameter_mm"],
        pedicel_length_mm=cul["pedicel_length_mm"],
        k_pj_Nm_per_rad=per[0]["k_pj_Nm_per_rad"],
        k_knuckle_Nm_per_rad=per[0]["k_knuckle_Nm_per_rad"],
        k_twist_Nm_per_rad=per[0]["k_twist_Nm_per_rad"],
        detach_bending_moment_Nm=per[0]["detach_bending_moment_Nm"],
        detach_twist_moment_Nm=per[0]["detach_twist_moment_Nm"],
        detach_angle_rad=per[0]["detach_angle_rad"],
        k_series_N_per_m_min=round(min(ks), 4),
        k_series_N_per_m_max=round(max(ks), 4),
        k_series_N_per_m_mean=round(sum(ks) / len(ks), 4),
    )
    # per-anchor values, because levers differ
    for e, p in zip(anchors, per):
        e["k_series_N_per_m"] = p["k_series_N_per_m"]
        e["detach_force_N"] = p["detach_force_N"]
    src = open(a.anchors).read()
    # The comment head, WITHOUT the block this script wrote last time: keeping
    # it made every regeneration append another copy of the same paragraph.
    head = []
    for l in src.splitlines():
        if not l.startswith("#"):
            continue
        if l.startswith("# `meta` and the per-anchor"):
            break
        head.append(l)
    while head and head[-1].strip() == "#":
        head.pop()
    head = "\n".join(head)
    with open(a.anchors, "w") as fh:
        fh.write(head + "\n#\n")
        fh.write("# `meta` and the per-anchor k_series_N_per_m / detach_force_N below are\n"
                 "# DERIVED by scripts/derive_pedicel_meta.py from tomato_biophysics.yaml,\n"
                 "# the same inputs the SDF joint stiffnesses come from. THIS IS THE ONLY\n"
                 "# PLACE THEY ARE DECLARED -- do not restate them anywhere else. The\n"
                 "# previous second copy (single_plant.yaml stiffness_n_per_m: 250.0)\n"
                 "# disagreed with the SDF by 41x. See D-43.\n")
        fh.write(yaml.safe_dump({"meta": meta}, sort_keys=False, default_flow_style=False))
        fh.write(yaml.safe_dump({"fruit_anchors": anchors}, sort_keys=False,
                                default_flow_style=False))
    print("meta injected into %s" % a.anchors)
    print("  cultivar %s | k_series %.2f .. %.2f N/m (mean %.2f) | Mb %.5f N.m | "
          "detach angle %.3f rad | fruit_radius_m %.6f"
          % (meta["cultivar"], meta["k_series_N_per_m_min"],
             meta["k_series_N_per_m_max"], meta["k_series_N_per_m_mean"],
             meta["detach_bending_moment_Nm"], meta["detach_angle_rad"],
             meta["fruit_radius_m"]))


if __name__ == "__main__":
    main()
