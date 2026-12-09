"""pick_place.launch.py wiring, evaluated with its default arguments.

Covers three readiness fixes at the level they live -- the launch file:
  T1.3  the recorder listens where the abscission node publishes
  T1.4  every arm command source is behind arm_cmd_arbiter
  T1.5  pick_place starts no bucket_tf_publisher of its own (bringup does)
The launch's own OpaqueFunction is called with a LaunchContext holding the
declared defaults; nothing is started.
"""
import importlib.util
import os

import pytest

launch = pytest.importorskip("launch")
launch_ros = pytest.importorskip("launch_ros")
from launch import LaunchContext                       # noqa: E402
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,  # noqa: E402
                            OpaqueFunction, RegisterEventHandler, TimerAction)
from launch_ros.actions import Node                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PICK_PLACE = os.path.join(HERE, "..", "launch", "pick_place.launch.py")


def _load(path):
    spec = importlib.util.spec_from_file_location("ld_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nodes(overrides=None):
    mod = _load(PICK_PLACE)
    ld = mod.generate_launch_description()
    ctx = LaunchContext()
    for e in ld.entities:
        if isinstance(e, DeclareLaunchArgument):
            ctx.launch_configurations[e.name] = e.default_value[0].perform(ctx) \
                if e.default_value else ""
    for k, v in (overrides or {}).items():
        ctx.launch_configurations[k] = v
    out = []
    for e in ld.entities:
        if isinstance(e, OpaqueFunction):
            out += e._OpaqueFunction__function(ctx)
    return list(_walk(out, ctx)), ctx


def _walk(entities, ctx):
    """Nodes, also those held by event handlers and timers (pick_place starts
    most of its nodes after the controllers are ready). The included sim
    bring-up is a different launch file and is not entered."""
    for e in entities if isinstance(entities, (list, tuple)) else [entities]:
        if isinstance(e, Node):
            yield e
        elif isinstance(e, RegisterEventHandler):
            yield from _walk(e.event_handler._EventHandler__entities, ctx)
        elif isinstance(e, OpaqueFunction):
            yield from _walk(e._OpaqueFunction__function(ctx) or [], ctx)
        elif isinstance(e, TimerAction):
            yield from _walk(list(e.actions), ctx)
        elif isinstance(e, IncludeLaunchDescription):
            continue
        elif hasattr(e, "get_sub_entities"):
            yield from _walk(e.get_sub_entities(), ctx)


def _exe(n):
    return n._Node__node_executable


def _sub(ctx, v):
    """Evaluate a launch-normalised key/value: tuples of Substitutions -> str."""
    from launch.substitution import Substitution
    from launch.utilities import perform_substitutions
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, Substitution) for x in v):
        return perform_substitutions(ctx, list(v))
    return v


def _yaml(v):
    import yaml
    return yaml.safe_load(v) if isinstance(v, str) else v


def _params(n, ctx=None):
    ctx = ctx or LaunchContext()
    merged = {}
    for p in n._Node__parameters or []:
        if isinstance(p, dict):
            # launch_ros serialises parameter VALUES as YAML documents
            merged.update({_sub(ctx, k): _yaml(_sub(ctx, v)) for k, v in p.items()})
    return merged


def _remaps(n, ctx):
    from launch.utilities import perform_substitutions
    return {perform_substitutions(ctx, a): perform_substitutions(ctx, b)
            for a, b in (n._Node__remappings or [])}


@pytest.fixture(scope="module")
def evaluated():
    try:
        return _nodes()
    except Exception as exc:                            # needs an installed overlay
        pytest.skip("pick_place could not be evaluated here: %s" % exc)


@pytest.fixture(scope="module")
def default_nodes(evaluated):
    return evaluated[0]


def test_t15_no_second_bucket_tf_publisher(default_nodes):
    assert [n for n in default_nodes if _exe(n) == "bucket_tf_publisher"] == []


def test_t15_legacy_flag_restores_the_duplicate():
    try:
        nodes, _ = _nodes({"legacy_bucket_tf_duplicate": "true"})
    except Exception as exc:
        pytest.skip(str(exc))
    assert len([n for n in nodes if _exe(n) == "bucket_tf_publisher"]) == 1


def test_t14_every_arm_source_is_behind_the_arbiter(default_nodes):
    by_exe = {_exe(n): n for n in default_nodes}
    assert _params(by_exe["home_pose_node"])["command_topic"] == "/arm_cmd/home_pose"
    assert _params(by_exe["grasp_sequencer_node"])["command_topic"] == "/arm_cmd/sequencer"
    arb = _params(by_exe["arm_cmd_arbiter"])
    assert arb["output_topic"] == "/arm_velocity_controller/commands"
    assert arb["initial_owner"] == "home_pose"
    # no node of pick_place's own publishes straight to the controller
    direct = [_exe(n) for n in default_nodes
              if _params(n).get("command_topic") == "/arm_velocity_controller/commands"]
    assert direct == []


def test_t13_recorder_listens_where_the_node_publishes(evaluated):
    default_nodes, ctx = evaluated
    from ua_ibvs_sim.abscission_events import EVENTS_TOPIC
    rec = [n for n in default_nodes if _exe(n) == "pipeline_recorder_node"]
    assert rec, "recorder not started with record:=true"
    assert _remaps(rec[0], ctx)["~/abscission"] == EVENTS_TOPIC


def test_t21_rate_ceiling_reaches_every_commanding_node(default_nodes):
    by_exe = {_exe(n): n for n in default_nodes}
    for exe in ("home_pose_node", "grasp_sequencer_node"):
        assert _params(by_exe[exe])["joint_rate_clamp"] is True, exe
    # transit legs are no longer planned above the ceiling
    assert "transit_vmax" not in _params(by_exe["grasp_sequencer_node"])


def test_t23_watchdog_is_on_in_the_arbiter(default_nodes):
    arb = [n for n in default_nodes if _exe(n) == "arm_cmd_arbiter"][0]
    assert _params(arb)["watchdog"] is True


def _servo_include_args(overrides=None):
    """launch_arguments pick_place hands servo.launch.py, evaluated."""
    return _include_args("servo.launch.py", overrides)


def _include_args(suffix, overrides=None):
    """launch_arguments pick_place hands the included launch file `suffix`."""
    mod = _load(PICK_PLACE)
    ld = mod.generate_launch_description()
    ctx = LaunchContext()
    for e in ld.entities:
        if isinstance(e, DeclareLaunchArgument):
            ctx.launch_configurations[e.name] = e.default_value[0].perform(ctx) \
                if e.default_value else ""
    ctx.launch_configurations.update(overrides or {})

    def walk(es):
        for e in es if isinstance(es, (list, tuple)) else [es]:
            if isinstance(e, IncludeLaunchDescription):
                yield e
            elif isinstance(e, RegisterEventHandler):
                yield from walk(e.event_handler._EventHandler__entities)
            elif isinstance(e, OpaqueFunction):
                yield from walk(e._OpaqueFunction__function(ctx) or [])
            elif isinstance(e, TimerAction):
                yield from walk(list(e.actions))
    from launch.utilities import perform_substitutions

    def txt(x):
        """A launch value as text: plain str, one Substitution, or a list of them."""
        if isinstance(x, str):
            return x
        return perform_substitutions(ctx, list(x) if isinstance(x, (list, tuple)) else [x])
    for inc in walk([e for e in ld.entities if isinstance(e, OpaqueFunction)]):
        # .location is a placeholder string until the source is expanded;
        # evaluate the substitution it was built from instead
        src = txt(inc.launch_description_source._LaunchDescriptionSource__location)
        if src.endswith(suffix):
            return {txt(k): txt(v) for k, v in inc.launch_arguments}
    raise AssertionError("%s is not included" % suffix)


def test_t31_radius_hold_is_off_by_default_and_reaches_the_servo(evaluated):
    args = _servo_include_args()
    assert args["radius_hold"] == "false"
    assert _servo_include_args({"radius_hold": "true"})["radius_hold"] == "true"


def test_t31_servo_gets_the_detector_radius_unrounded(evaluated):
    nodes, ctx = evaluated
    det = [n for n in nodes if "fruit_radius_m" in _params(n)
           and _exe(n) not in ("grasp_sequencer_node",)]
    assert det, "no node takes fruit_radius_m"
    assert float(_servo_include_args()["fruit_radius_m"]) == \
        pytest.approx(_params(det[0])["fruit_radius_m"], abs=1e-12)


def test_t32_feedforward_is_off_by_default_and_reaches_the_servo(evaluated):
    assert _servo_include_args()["feedforward"] == "false"
    assert _servo_include_args({"feedforward": "true"})["feedforward"] == "true"


def test_t33_gain_schedule_reaches_the_servo(evaluated):
    args = _servo_include_args()
    for k in ("lambda_0", "lambda_inf", "lambda_dot_0", "step_frac"):
        assert args[k] == "", k                    # empty = params.py's default
    assert _servo_include_args({"servo_lambda_inf": "2.0"})["lambda_inf"] == "2.0"


def test_t34_gain_mode_live_starts_no_uncertainty_node(default_nodes):
    assert _servo_include_args()["gain_mode"] == "live"
    assert not [n for n in default_nodes if _exe(n) == "uncertainty_node"]


def test_t34_gated_starts_the_uncertainty_node_on_this_detector():
    try:
        nodes, ctx = _nodes({"gain_mode": "gated"})
    except Exception as exc:
        pytest.skip("pick_place could not be evaluated here: %s" % exc)
    unc = [n for n in nodes if _exe(n) == "uncertainty_node"]
    assert len(unc) == 1
    assert _remaps(unc[0], ctx)["~/detections"] == "/tomato_detector/detections"
    assert _servo_include_args({"gain_mode": "gated"})["gain_mode"] == "gated"


def test_t34_unknown_gain_mode_is_refused():
    with pytest.raises(ValueError, match="gain_mode"):
        _nodes({"gain_mode": "sometimes"})


def test_defect20_cycle_counts_placed_fruit_by_default(default_nodes):
    seq = [n for n in default_nodes if _exe(n) == "grasp_sequencer_node"][0]
    assert _params(seq)["legacy_harvest_count"] is False



def test_t35_detach_is_straight_by_default_and_bend_pull_on_request():
    seq = lambda nodes: [n for n in nodes if _exe(n) == "grasp_sequencer_node"][0]
    try:
        nodes, _ = _nodes()
        bent, _ = _nodes({"detach_mode": "bend_pull", "bend_pull_side": "-1"})
    except Exception as exc:
        pytest.skip("pick_place could not be evaluated here: %s" % exc)
    assert _params(seq(nodes))["detach_mode"] == "straight"
    assert "retreat_m" not in _params(seq(nodes))          # empty = node default
    assert _params(seq(bent))["detach_mode"] == "bend_pull"
    assert _params(seq(bent))["bend_pull_side"] == -1


def test_t35_pedicel_twist_reaches_the_sim_bringup(evaluated):
    assert _include_args("bringup.launch.py")["pedicel_twist"] == "false"
    assert _include_args("bringup.launch.py", {"pedicel_twist": "true"})["pedicel_twist"] == "true"


def test_defect19_place_path_backs_out_by_default(default_nodes):
    seq = [n for n in default_nodes if _exe(n) == "grasp_sequencer_node"][0]
    assert _params(seq)["legacy_place_path"] is False


def test_t36_target_retention_reaches_servo_and_sequencer():
    try:
        nodes, _ = _nodes({"target_retention": "true"})
    except Exception as exc:
        pytest.skip("pick_place could not be evaluated here: %s" % exc)
    seq = [n for n in nodes if _exe(n) == "grasp_sequencer_node"][0]
    assert _params(seq)["target_retention"] is True
    assert _servo_include_args({"target_retention": "true"})["target_retention"] == "true"
    assert _servo_include_args()["target_retention"] == "false"


def test_t41_carry_mode_maps_onto_rigid_carry(evaluated):
    assert _include_args("bringup.launch.py")["rigid_carry"] == "true"
    assert _include_args("bringup.launch.py", {"carry_mode": "friction"})["rigid_carry"] == "false"
    with pytest.raises(ValueError, match="carry_mode"):
        _include_args("bringup.launch.py", {"carry_mode": "glue"})


def test_t42_disturbances_off_by_default_seeded_when_on(default_nodes):
    assert not [n for n in default_nodes if _exe(n) == "harvest_disturbances"]
    try:
        nodes, _ = _nodes({"disturbances": "true", "seed": "5"})
    except Exception as exc:
        pytest.skip("pick_place could not be evaluated here: %s" % exc)
    d = [n for n in nodes if _exe(n) == "harvest_disturbances"]
    assert len(d) == 1 and _params(d[0])["seed"] == 5


def test_t43_injected_errors_off_by_default(default_nodes):
    exes = {_exe(n) for n in default_nodes}
    assert "image_delay_relay" not in exes and "actuator_lag" not in exes
    assert _include_args("bringup.launch.py")["hand_eye_err_xyz"] == "0 0 0"
    arb = [n for n in default_nodes if _exe(n) == "arm_cmd_arbiter"][0]
    assert _params(arb)["output_topic"] == "/arm_velocity_controller/commands"


def test_t43_injected_errors_on():
    try:
        nodes, ctx = _nodes({"image_latency": "true", "actuator_errors": "true",
                             "hand_eye_error": "true", "seed": "3"})
    except Exception as exc:
        pytest.skip("pick_place could not be evaluated here: %s" % exc)
    by = {_exe(n): n for n in nodes}
    assert _remaps(by["tomato_detector_node"], ctx)["~/image"] == "/gemini305/color/image_delayed"
    assert _params(by["arm_cmd_arbiter"])["output_topic"] == "/arm_velocity_controller/commands_raw"
    assert _params(by["arm_cmd_arbiter"])["image_topic"] == "/gemini305/color/image_delayed"
    assert _params(by["actuator_lag"])["output_topic"] == "/arm_velocity_controller/commands"
    he = _include_args("bringup.launch.py", {"hand_eye_error": "true", "seed": "3"})
    assert he["hand_eye_err_xyz"] != "0 0 0"
    assert max(abs(float(v)) for v in he["hand_eye_err_xyz"].split()) <= 0.003


def test_t43_actuator_errors_need_the_arbiter():
    with pytest.raises(ValueError, match="cmd_arbiter"):
        _nodes({"actuator_errors": "true", "cmd_arbiter": "false"})


def test_t44_perception_can_take_the_drivers_16uc1_depth():
    try:
        nodes, ctx = _nodes({"perception_depth": "16UC1"})
    except Exception as exc:
        pytest.skip("pick_place could not be evaluated here: %s" % exc)
    det = [n for n in nodes if _exe(n) == "tomato_detector_node"][0]
    assert _remaps(det, ctx)["~/depth"] == "/gemini305/depth/image_mm"
    with pytest.raises(ValueError, match="perception_depth"):
        _nodes({"perception_depth": "8UC1"})


def test_t53_headless_rendering_reaches_the_sim(evaluated):
    assert _include_args("bringup.launch.py")["headless_rendering"] == "false"
    assert _include_args("bringup.launch.py", {"headless_rendering": "true"})["headless_rendering"] == "true"
