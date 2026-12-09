"""Runtime nodes must not subscribe to ground truth (readiness T1.7)."""
from ua_ibvs_sim import ground_truth_guard as G


def test_simulator_and_scoring_subscribers_are_allowed():
    subs = {"/sim/link_poses": ["/fruit_field", "/abscission_node_enhanced", "/grasp_attach",
                                "/tactile_node", "/grasp_scorer", "/pipeline_recorder",
                                "/occlusion_meter", "/rosbag2_recorder"]}
    assert G.violations(subs) == []


def test_the_sequencer_subscribing_is_a_violation():
    """What the baseline did: LinkPoseCache in grasp_sequencer (defect #8)."""
    subs = {"/sim/link_poses": ["/fruit_field", "/grasp_sequencer"],
            "/sim/link_poses_all": ["/grasp_sequencer"]}
    assert G.violations(subs) == [("/sim/link_poses", "/grasp_sequencer"),
                                  ("/sim/link_poses_all", "/grasp_sequencer")]


def test_oracle_topics_only_with_oracle_mode():
    subs = {"/fruit_ground_truth/oracle_targets": ["/grasp_sequencer"]}
    assert G.violations(subs) == [("/fruit_ground_truth/oracle_targets", "/grasp_sequencer")]
    assert G.violations(subs, allow_oracle=True) == []


def test_namespaced_runtime_node_is_still_caught():
    assert G.violations({"/sim/link_poses": ["/robot1/hybrid_node"]}) == [
        ("/sim/link_poses", "/robot1/hybrid_node")]


def test_the_default_sequencer_does_not_build_a_pose_cache():
    """grasp_sequencer subscribes only in its ground-truth modes."""
    import pytest
    G2 = pytest.importorskip("visual_servo_control.grasp_sequencer_node")
    s = object.__new__(G2.Sequencer)
    for gv, fast, src, expect in [("sensors", True, "detector", False),
                                  ("legacy", True, "detector", True),
                                  ("sensors", False, "detector", True),
                                  ("sensors", True, "oracle", True)]:
        s.grasp_verify, s.fast_mode, s.target_source = gv, fast, src
        assert s._uses_ground_truth() is expect, (gv, fast, src)
    s.poses = None
    assert s._fruit_poses() == {}
