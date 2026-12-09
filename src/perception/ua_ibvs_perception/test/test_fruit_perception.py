"""fruit_perception against exact synthetic frames: a ray-cast spheroid in
front of a flat backdrop, coloured from a stage's CIELAB."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parents[1] / "sim" / "ua_ibvs_sim"
sys.path[:0] = [str(ROOT), str(SIM)]
from ua_ibvs_perception import fruit_perception as P  # noqa: E402
from ua_ibvs_sim import fruit_model as M  # noqa: E402

BIO = ROOT.parents[1] / "sim" / "tomato_plantation_description" / "config" / "tomato_biophysics.yaml"
W, H = 640, 400
FX = (W / 2) / np.tan(np.radians(94.0) / 2)   # gemini305 colour hfov
K = (FX, FX, W / 2 - 0.5, H / 2 - 0.5)


def render(a, c, D, rgb_fruit, rgb_bg=(0.19, 0.36, 0.13), bg_z=0.6, off=(0.0, 0.0)):
    """Spheroid (equatorial a, polar c along camera y) centred at range D."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dx, dy = (u - K[2]) / K[0], (v - K[3]) / K[1]
    x0, y0, z0 = off[0], off[1], D
    # ray p = t*(dx, dy, 1); ((p-x0)^2 + (pz-z0)^2)/a^2 + (py-y0)^2/c^2 = 1
    A = (dx ** 2 + 1) / a ** 2 + dy ** 2 / c ** 2
    B = -2 * ((dx * x0 + z0) / a ** 2 + dy * y0 / c ** 2)
    C = (x0 ** 2 + z0 ** 2) / a ** 2 + y0 ** 2 / c ** 2 - 1
    disc = B * B - 4 * A * C
    hit = disc >= 0
    t = np.where(hit, (-B - np.sqrt(np.where(hit, disc, 0))) / (2 * A), np.inf)
    depth = np.where(hit, t, bg_z)
    img = np.empty((H, W, 3))
    img[:] = rgb_bg
    img[hit] = rgb_fruit
    return img, depth, hit


@pytest.fixture(scope="module")
def table():
    return M.load_table(str(BIO))


def test_vectorised_lab_matches_scalar():
    rgb = np.random.default_rng(0).uniform(0, 1, (50, 3))
    vec = P.srgb_to_lab(rgb)
    for r, l in zip(rgb, vec):
        assert np.allclose(l, M.srgb_to_lab(r), atol=1e-6)


def test_segmentation_finds_the_fruit_not_the_backdrop():
    img, depth, hit = render(0.03, 0.027, 0.2, (0.8, 0.1, 0.1))
    mask = P.segment(depth)
    assert (mask == hit).mean() > 0.999


def test_segmentation_does_not_absorb_an_object_behind_the_fruit():
    img, depth, hit = render(0.03, 0.027, 0.2, (0.8, 0.1, 0.1))
    behind = np.zeros_like(hit)
    behind[150:250, 250:400] = True            # overlaps the fruit in the image
    depth = np.where(hit, depth, np.where(behind, 0.32, depth))
    mask = P.segment(depth)
    assert (mask == hit).mean() > 0.999


@pytest.mark.parametrize("a,c", [(0.015, 0.015), (0.03, 0.027), (0.036, 0.029)])
def test_silhouette_recovers_axes(a, c):
    _, depth, _ = render(a, c, 0.2, (0.8, 0.1, 0.1))
    r_eq, r_pol, D = P.silhouette_axes(depth, P.segment(depth), K[0], K[1])
    assert r_eq == pytest.approx(a, rel=0.03)
    assert r_pol == pytest.approx(c, rel=0.05)
    assert D == pytest.approx(0.2, rel=0.02)


def test_spheroid_fit_on_clean_points():
    _, depth, _ = render(0.03, 0.027, 0.2, (0.8, 0.1, 0.1))
    mask = P.segment(depth)
    r_eq, r_pol, ctr = P.spheroid_fit(P.backproject(depth, mask, *K))
    assert r_eq == pytest.approx(0.03, rel=0.03)
    assert ctr[2] == pytest.approx(0.2, rel=0.02)


def test_depth_noise_scales_with_range_squared():
    rng = np.random.default_rng(1)
    z = np.full((200, 200), 0.2)
    s1 = np.std(P.depth_noise(z, rng, 0.01, 0.5, 1280, 640) - z)
    s2 = np.std(P.depth_noise(2 * z, rng, 0.01, 0.5, 1280, 640) - 2 * z)
    assert s1 == pytest.approx(0.01 * 0.2 * 0.4 * 2, rel=0.05)
    assert s2 / s1 == pytest.approx(4.0, rel=0.1)


def test_grey_world_removes_a_colour_cast():
    img, _, _ = render(0.03, 0.027, 0.2, (0.6, 0.6, 0.6), rgb_bg=(0.5, 0.5, 0.5))
    cast = np.clip(img * np.array([1.2, 1.0, 0.8]), 0, 1)
    fixed, _ = P.grey_world(cast)
    assert np.allclose(fixed.reshape(-1, 3).mean(0), fixed.reshape(-1, 3).mean(), atol=1e-3)


def test_colour_features_recover_stage_lab(table):
    for s in P.STAGES:
        lab = M.stage_lab(table, s)
        img, depth, _ = render(0.03, 0.027, 0.2, M.lab_to_srgb(*lab))
        f = P.colour_features(img, P.segment(depth))
        assert f["L"] == pytest.approx(lab[0], abs=0.5)
        assert f["hue_deg"] == pytest.approx(np.degrees(np.arctan2(lab[2], lab[1])), abs=1.0)


def test_lda_separates_stage_means_and_round_trips(table):
    rng = np.random.default_rng(2)
    X, y = [], []
    for s in P.STAGES:
        for _ in range(30):
            spec = M.sample_fruit(table, rng, "x", "cherry", s)
            img, depth, _ = render(0.015, 0.015, 0.2, spec.rgb)
            X.append(P.feature_vector(P.colour_features(img, P.segment(depth))))
            y.append(s)
    m = P.RipenessLDA().fit(X, y)
    acc = np.mean([m.predict(x)[0] == t for x, t in zip(X, y)])
    assert acc > 0.7          # source colour ranges overlap between adjacent stages
    m2 = P.RipenessLDA.from_json(m.to_json())
    assert m2.predict(X[0])[2] == pytest.approx(m.predict(X[0])[2])


def test_estimate_end_to_end(table):
    lab = M.stage_lab(table, "red")
    img, depth, _ = render(0.03, 0.027, 0.2, M.lab_to_srgb(*lab))
    out, why = P.estimate(img, depth, K)
    assert why == "" and out["r_equatorial_m"] == pytest.approx(0.03, rel=0.05)


def test_reference_balance_recovers_leaf_and_fruit_under_magenta_light(table):
    leaf = table["leaf"]["rgb"]
    lab = M.stage_lab(table, "turning")
    img, depth, hit = render(0.03, 0.027, 0.2, M.lab_to_srgb(*lab), rgb_bg=leaf)
    tinted = np.clip(img * np.array([1.3, 0.5, 1.2]), 0, 1)
    fixed, _ = P.reference_balance(tinted, hit, depth, leaf)
    assert np.allclose(fixed[~hit].mean(0), leaf, atol=0.01)
    f = P.colour_features(fixed, hit, lit_fraction=1.0)
    assert f["hue_deg"] == pytest.approx(np.degrees(np.arctan2(lab[2], lab[1])), abs=3.0)


# ------------------------------------------------------------- v4, Task 5
def test_patch_balance_recovers_a_coloured_illuminant():
    rng = np.random.default_rng(0)
    albedo = np.array([0.5, 0.5, 0.5])
    light = np.array([1.0, 0.25, 0.85])                 # the grow lamp's colour
    scene = rng.uniform(0.1, 0.6, (60, 80, 3))
    scene[10:30, 50:70] = albedo                        # the card
    img = np.clip(scene * light, 0, 1)
    out, g = P.patch_balance(img, (52, 68, 12, 28), albedo)
    np.testing.assert_allclose(g, 1.0 / light, rtol=1e-6)
    np.testing.assert_allclose(out[40, 10], np.clip(scene[40, 10], 0, 1), atol=1e-6)
    assert P.patch_balance(img, None, albedo) is None
    dark = img.copy()
    dark[10:30, 50:70] = 0.0                            # card not lit / not seen
    assert P.patch_balance(dark, (52, 68, 12, 28), albedo) is None


def test_patch_box_projects_the_card_centre():
    K = (500.0, 500.0, 320.0, 200.0)
    u0, u1, v0, v1 = P.patch_box(K, (0.07, 0.0, 0.2), 0.03, shrink=1.0)
    assert (u0 + u1) / 2 == pytest.approx(320 + 500 * 0.07 / 0.2)
    assert u1 - u0 == pytest.approx(500 * 0.03 / 0.2)
    assert (v0 + v1) / 2 == pytest.approx(200.0)


def test_median_decision_minimises_stage_distance():
    S = list(P.STAGES)
    p = dict(zip(S, [0.4, 0.0, 0.0, 0.0, 0.0, 0.6]))   # bimodal: red most likely
    assert P.decide(p, S, "map") == "red"
    p = dict(zip(S, [0.0, 0.35, 0.3, 0.35, 0.0, 0.0]))
    assert P.decide(p, S, "median") == "turning"
    assert P.decide(p, S, "map") in ("breaker", "pink")


def test_ordinal_model_orders_stages_and_round_trips():
    rng = np.random.default_rng(1)
    S = list(P.STAGES)
    y = [S[i % 6] for i in range(600)]
    X = np.array([[S.index(s) + rng.normal(0, 0.3), rng.normal()] for s in y])
    m = P.RipenessOrdinal(features=("L", "a")).fit(X, y)
    acc = np.mean([m.predict(x)[0] == t for x, t in zip(X, y)])
    assert acc > 0.85
    m2 = P.load_model(m.to_json())
    assert m2.predict(X[7])[0] == m.predict(X[7])[0]
    assert abs(sum(m2.proba(X[3]).values()) - 1.0) < 1e-9
