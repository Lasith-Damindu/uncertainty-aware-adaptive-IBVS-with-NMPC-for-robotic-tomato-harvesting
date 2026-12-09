"""The optional pedicel twist spring in the fruit model (readiness T3.5)."""
import math
import re

import numpy as np
import pytest
import yaml

from ua_ibvs_sim import fruit_field as FF


def test_block_is_a_spring_about_the_given_axis():
    sdf = FF.twist_block_sdf([0, 0, -2.0], 0.0135458, 2.7e-4)
    assert '<link name="calyx_hub">' in sdf
    assert "<parent>calyx_hub</parent>" in sdf and "<child>fruit</child>" in sdf
    ax = [float(v) for v in re.search(r'<xyz expressed_in="__model__">([^<]*)</xyz>', sdf).group(1).split()]
    assert ax == pytest.approx([0, 0, -1])            # normalised
    assert float(re.search(r"<spring_stiffness>([^<]*)<", sdf).group(1)) == pytest.approx(0.0135458)


def test_the_weld_moves_to_the_hub_only_when_asked():
    plain = FF.pedicel_plugin_sdf("harvest", "plant", "p_ped2", "/d", "lib.so", "1.0")
    hub = FF.pedicel_plugin_sdf("harvest", "plant", "p_ped2", "/d", "lib.so", "1.0",
                                parent_link="calyx_hub")
    assert "<parent_link>fruit</parent_link>" in plain
    assert "<parent_link>calyx_hub</parent_link>" in hub
    up = FF.pedicel_plugin_sdf("upstream", "plant", "p_ped2", "/d", "", "1.0", parent_link="calyx_hub")
    assert "<parent_link>calyx_hub</parent_link>" in up


def test_twist_stiffness_is_derived_in_the_anchor_meta():
    """k_t = E I / ((1+nu)(Lp+Lz)), the pedicel and zone twisting in series."""
    from visual_servo_core import cultivar
    meta = yaml.safe_load(open(cultivar._share(*cultivar.ANCHORS)))["meta"]
    bio = yaml.safe_load(open(cultivar._share(*cultivar.BIOPHYSICS)))
    pdc, cul = bio["pedicel"], bio["cultivars"][meta["cultivar"]]
    I = math.pi * (cul["pedicel_diameter_mm"] * 1e-3) ** 4 / 64.0
    L = (cul["pedicel_length_mm"] + pdc["abscission_zone_length_mm"]) * 1e-3
    k_t = pdc["E_MPa"] * 1e6 * I / ((1 + pdc["poisson_ratio"]) * L)
    assert meta["k_twist_Nm_per_rad"] == pytest.approx(k_t, rel=1e-6)
    # far softer than the knuckle's bending: the twist is the compliant mode
    assert meta["k_twist_Nm_per_rad"] < 0.1 * meta["k_knuckle_Nm_per_rad"]
