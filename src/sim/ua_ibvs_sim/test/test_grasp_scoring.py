"""Ground-truth grasp scoring (readiness plan T1.1)."""
import math

import pytest

from ua_ibvs_sim import grasp_scoring as GS

# World poses read from the E0' bag (Report_results/T0/E0prime_seed2/
# ground_truth_poses_pick1.txt): t=77.60 s before the advance, t=107.60 s after
# the detach retreat. The sequencer scored this pick FAIL ("got None").
BEFORE = {"fruit_00": (0.310, 0.003, 1.031), "fruit_01": (0.257, -0.004, 0.982),
          "fruit_04": (0.295, -0.131, 1.183), "fruit_05": (0.238, -0.137, 1.133)}
AFTER = {"fruit_00": (0.272, -0.012, 1.036), "fruit_01": (0.256, -0.003, 0.982),
         "fruit_04": (0.295, -0.131, 1.183), "fruit_05": (0.238, -0.137, 1.133)}
JAW_AFTER = (0.257, -0.008, 1.050)
TARGET_WORLD = (0.312, -0.011, 1.027)    # jaw centre at the end of the advance


def test_track_maps_to_the_fruit_at_the_target():
    name, d = GS.map_target(TARGET_WORLD, BEFORE)
    assert name == "fruit_00"
    assert d < 0.02


def test_scripted_successful_grasp_is_verified():
    name, _ = GS.map_target(TARGET_WORLD, BEFORE)
    s = GS.score_grasp(BEFORE, AFTER, JAW_AFTER, name, 0.02, 0.06, 0.020, {"fruit_00"})
    assert s["verified"]
    assert s["picked"] == ["fruit_00"]
    assert s["target_moved_m"] == pytest.approx(0.0413, abs=5e-4)
    assert s["target_to_jaw_m"] == pytest.approx(0.0210, abs=5e-4)
    assert s["collateral"] == {}


def test_simultaneous_snapshots_cannot_verify():
    """Defect #15: 'before' read at the same instant as 'after'."""
    s = GS.score_grasp(AFTER, AFTER, JAW_AFTER, "fruit_00", 0.02, 0.06, 0.020, {"fruit_00"})
    assert not s["verified"] and s["picked"] == []


def test_wrong_fruit_picked_is_not_verified_and_target_is_reported():
    after = dict(BEFORE, fruit_01=(0.255, -0.010, 1.045))
    s = GS.score_grasp(BEFORE, after, JAW_AFTER, "fruit_00", 0.02, 0.06, 0.020, {"fruit_01"})
    assert not s["verified"]
    assert s["picked"] == ["fruit_01"]
    assert s["collateral"] == {"fruit_01": pytest.approx(0.0633, abs=5e-4)}


def test_fruit_knocked_off_is_collateral_not_a_pick():
    after = dict(AFTER, fruit_05=(0.193, -0.173, 1.021))   # E0' pick 4
    s = GS.score_grasp(BEFORE, after, JAW_AFTER, "fruit_00", 0.02, 0.06, 0.020,
                       {"fruit_00", "fruit_05"})
    assert s["verified"]
    assert "fruit_05" in s["collateral"] and "fruit_05" not in s["picked"]


def test_no_fruit_means_no_target():
    assert GS.map_target(TARGET_WORLD, {}) == (None, float("inf"))


def test_moved_and_near_but_still_attached_is_not_picked():
    """T1.1 integration grasp 2: fruit_05 pushed 25.9 mm, near the jaw, not detached."""
    s = GS.score_grasp(BEFORE, AFTER, JAW_AFTER, "fruit_00", 0.02, 0.06, 0.020, set())
    assert not s["verified"]
    assert s["picked"] == [] and s["target_detached"] is False


def test_grip_force_vs_bruise_by_ripeness():
    """T2.4: E0' pick 1 peaked at 6.31 N on a red fruit (F_crush from bioyield 14 N)."""
    g = GS.grip_force_vs_bruise(6.31, {"stage": "red", "F_crush_N": 14.0}, 6.0)
    assert g["below_safe_grip"] is False and g["bruise_margin"] == pytest.approx(2.22, abs=0.01)
    g = GS.grip_force_vs_bruise(5.0, {"stage": "green", "F_crush_N": 52.0}, 6.0)
    assert g["below_safe_grip"] is True and g["bruise_margin"] == pytest.approx(10.4)
    assert GS.grip_force_vs_bruise(None, None, 6.0)["below_safe_grip"] is None


def _handoff(R_used, z_true=0.20, u=330.0, v=190.0):
    fx = 298.4
    return {"event": "converged", "t": 1.0, "node": "hybrid_node", "radius_hold": True,
            "u": u, "v": v, "r_px": fx * 0.0241 / z_true, "fx": fx, "fy": fx,
            "cx": 320.0, "cy": 180.0, "R_used_m": R_used, "R_prior_m": 0.02735,
            "Z_radius_m": fx * R_used / (fx * 0.0241 / z_true), "Z_depth_m": None,
            "cam_p_base": [0.0, 0.0, 0.0], "cam_R_base": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "hold": {"R_hat_m": R_used, "n": 9}}


def test_handoff_range_error_against_ground_truth():
    """T3.1: the prior ranges a 24.1 mm fruit long; the held radius does not."""
    fx, z = 298.4, 0.20
    fruit = {"fruit_00": ((330 - 320) * z / fx, (190 - 180) * z / fx, z),
             "fruit_01": (0.05, 0.0, 0.25)}
    s = GS.score_handoff(_handoff(0.02735), fruit, {"fruit_00": 0.0241})
    assert s["target"] == "fruit_00" and s["target_pixel_dist_px"] < 1e-9
    assert s["err_radius_m"] == pytest.approx(z * (0.02735 / 0.0241 - 1.0))
    assert s["R_used_err_m"] == pytest.approx(0.00325)
    s = GS.score_handoff(_handoff(0.0241), fruit, {"fruit_00": 0.0241})
    assert s["err_radius_m"] == pytest.approx(0.0, abs=1e-12)
    assert s["err_depth_m"] is None


def test_handoff_ignores_fruit_behind_the_camera():
    s = GS.score_handoff(_handoff(0.0241), {"fruit_00": (0.0, 0.0, -0.2)})
    assert s["target"] is None and "no fruit" in s["why"]


def _crate():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    return open(os.path.join(here, "..", "models", "crate", "model.sdf")).read()


def test_crate_interior_is_derived_from_its_sdf():
    """T3.7: walls at +-0.0875 m, 5 mm thick; floor top 0.935; rim 0.9975."""
    i = GS.crate_interior(_crate())
    assert i["half_x"] == pytest.approx(0.085) and i["half_y"] == pytest.approx(0.085)
    assert i["z_floor"] == pytest.approx(0.935) and i["z_rim"] == pytest.approx(0.9975)


def test_placement_inside_and_outside():
    i = GS.crate_interior(_crate())
    crate = (0.1226, -0.2628, 0.0)
    # a 27 mm fruit resting on the floor near the centre
    ok = GS.score_placement((0.13, -0.25, 0.935 + 0.027), crate, 0.0, i)
    assert ok["inside"] and ok["margins_m"]["floor"] == pytest.approx(0.027)
    # on the stand top beside the crate
    out = GS.score_placement((0.1226 + 0.12, -0.2628, 0.95), crate, 0.0, i)
    assert not out["inside"] and out["margins_m"]["x"] < 0
    # dropped on the ground
    assert not GS.score_placement((0.12, -0.26, 0.03), crate, 0.0, i)["inside"]


def test_placement_respects_the_crate_yaw():
    i = GS.crate_interior(_crate())
    p = GS.score_placement((0.08, 0.0, 0.96), (0.0, 0.0, 0.0), math.pi / 4, i)
    # 0.08 along world x is 0.057 along each crate axis: inside
    assert p["inside"]


def test_a_fruit_already_off_the_plant_is_not_collateral():
    """S35: fruit_00, dropped by grasp 1, rolled 12.6 m during grasp 2."""
    after = dict(BEFORE, fruit_00=(12.0, 3.0, 0.03))
    s = GS.score_grasp(BEFORE, after, JAW_AFTER, "fruit_05", 0.02, 0.06, 0.020, set(),
                       off_plant={"fruit_00"})
    assert s["collateral"] == {} and s["off_plant_before"] == ["fruit_00"]
    s = GS.score_grasp(BEFORE, after, JAW_AFTER, "fruit_05", 0.02, 0.06, 0.020, set())
    assert "fruit_00" in s["collateral"]


def test_sustained_peak_ignores_a_single_impulse():
    """S36: one 9.65 N sample at the pedicel's snap on a steady 5.2 N grip (50 Hz)."""
    samples = [(i * 0.02, 5.2) for i in range(50)]
    samples[25] = (0.5, 9.65)
    assert max(f for _, f in samples) == 9.65
    assert GS.sustained_peak(samples) == pytest.approx(5.2)
    # a sustained over-squeeze is still caught
    hold = [(i * 0.02, 7.0 if 20 <= i < 35 else 5.0) for i in range(50)]
    assert GS.sustained_peak(hold) == pytest.approx(7.0)
    assert GS.sustained_peak([]) is None


def test_episode_detachments_books_breaks_outside_grasp_windows():
    # fruit_09 (never a target) broke between grasp windows; fruit_04 reported twice
    out = GS.episode_detachments([(80.1, "fruit_00"), (145.0, "fruit_09"), (160.2, "fruit_04"),
                                  (161.0, "fruit_04")],
                                 {"fruit_00", "fruit_05", "fruit_04"})
    assert [b["fruit"] for b in out["breaks"]] == ["fruit_00", "fruit_09", "fruit_04"]
    assert out["target_breaks"] == ["fruit_00", "fruit_04"]
    assert out["other_breaks"] == ["fruit_09"]
    assert GS.episode_detachments([], set()) == {"breaks": [], "target_breaks": [],
                                                 "other_breaks": []}
