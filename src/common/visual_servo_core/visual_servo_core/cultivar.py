"""The cultivar's fruit radius: ONE source for every size prior (readiness T1.6).

The prior is the cultivar's equivalent radius, R = d_eq / 2, declared once in
tomato_plantation_description/config/tomato_biophysics.yaml and copied into the
anchor table's `meta.fruit_radius_m` by scripts/derive_pedicel_meta.py, which
also records WHICH cultivar the crop is. This module reads the anchor meta and
cross-checks it against the biophysics table, so a stale meta fails loudly.

Before this, the prior was 20 mm in the uncertainty estimator and the analytic
RL environment, 35 mm in two launch defaults and 27.35 mm only in the servo
when started through pick_place (Report_results/T0/defects_confirmed.md #11c).
"""
import os
from pathlib import Path

import yaml

#: the harvest crop's anchor table; its meta names the cultivar
ANCHORS = ("ua_ibvs_sim", "config/fruit_anchors.yaml")
BIOPHYSICS = ("tomato_plantation_description", "config/tomato_biophysics.yaml")


def _share(pkg, rel):
    """Installed share file, else the source tree (plain pytest from a checkout)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory(pkg), rel)
        if os.path.isfile(p):
            return p
    except Exception:                                   # noqa: BLE001
        pass
    src = Path(__file__).resolve().parents[3]           # .../src
    for sub in ("sim", "common", "control", "perception"):
        p = src / sub / pkg / rel
        if p.is_file():
            return str(p)
    raise FileNotFoundError("cannot find %s/%s installed or under %s" % (pkg, rel, src))


def fruit_radius_m(anchors_path=None, biophysics_path=None):
    """The cultivar's equivalent fruit radius in metres, cross-checked."""
    anchors_path = anchors_path or _share(*ANCHORS)
    meta = (yaml.safe_load(open(anchors_path)) or {}).get("meta") or {}
    if "fruit_radius_m" not in meta or "cultivar" not in meta:
        raise ValueError("%s has no meta.fruit_radius_m / meta.cultivar; run "
                         "scripts/derive_pedicel_meta.py" % anchors_path)
    bio = yaml.safe_load(open(biophysics_path or _share(*BIOPHYSICS)))
    cul = bio["cultivars"].get(meta["cultivar"])
    if cul is None:
        raise ValueError("anchor meta names cultivar %r, which %s does not declare"
                         % (meta["cultivar"], biophysics_path or BIOPHYSICS[1]))
    r_bio = 0.5 * float(cul["d_eq_mm"]) * 1e-3
    r = float(meta["fruit_radius_m"])
    if abs(r - r_bio) > 1e-6:
        raise ValueError("stale anchor meta: fruit_radius_m %.6f m but cultivar %s "
                         "d_eq/2 = %.6f m; re-run derive_pedicel_meta.py"
                         % (r, meta["cultivar"], r_bio))
    return r


#: The fruit's pole is seated INTO the calyx by this fraction of its polar
#: semi-axis: tomato_biophysics.yaml `pedicel.fruit_pole_embed_frac` (D-51),
#: read, not restated. make_aoc_plant.py:621/672 still writes its own 0.92;
#: test_single_source.py checks this formula against every anchor it wrote.


def _meta_and_cultivar(anchors_path=None, biophysics_path=None):
    anchors_path = anchors_path or _share(*ANCHORS)
    meta = (yaml.safe_load(open(anchors_path)) or {}).get("meta") or {}
    bio = yaml.safe_load(open(biophysics_path or _share(*BIOPHYSICS)))
    return meta, bio, bio["cultivars"][meta["cultivar"]]


def pedicel_lever_m(radius_m=None, anchors_path=None, biophysics_path=None):
    """Knuckle (abscission zone) -> fruit centre, m, for a fruit of radius_m
    (default the cultivar prior): the fruit-side pedicel Lp*(1 - az) plus the
    seated polar semi-axis (readiness T3.5: where bend-and-pull pivots)."""
    meta, bio, cul = _meta_and_cultivar(anchors_path, biophysics_path)
    R = fruit_radius_m(anchors_path, biophysics_path) if radius_m is None else float(radius_m)
    Lp = float(cul["pedicel_length_mm"]) * 1e-3
    az = float(bio["pedicel"]["abscission_zone_fraction"])
    embed = float(bio["pedicel"]["fruit_pole_embed_frac"])
    return Lp * (1.0 - az) + R * float(cul["polar_ratio"]) * embed


def detach_bend_rad(anchors_path=None):
    """Knuckle bend that alone reaches the bending limit, M_lim / k_knuckle
    (anchor meta detach_angle_rad, derive_pedicel_meta.py). The report's
    "32 degrees" (H4) is this number, 0.5545 rad = 31.8 deg."""
    meta = (yaml.safe_load(open(anchors_path or _share(*ANCHORS))) or {}).get("meta") or {}
    if "detach_angle_rad" not in meta:
        raise ValueError("anchor meta has no detach_angle_rad; run derive_pedicel_meta.py")
    return float(meta["detach_angle_rad"])


def fruit_mass_kg(anchors_path=None):
    """The cultivar's nominal fruit mass, kg (anchor meta fruit_mass_g, which
    derive_pedicel_meta.py copies from tomato_biophysics.yaml)."""
    meta = (yaml.safe_load(open(anchors_path or _share(*ANCHORS))) or {}).get("meta") or {}
    return float(meta["fruit_mass_g"]) * 1e-3
