"""abscission_node_enhanced: knuckle bending must reach the envelope (v6
step H). The joint names carry the anchor ID; the pedicel holds the anchor
NAME, and the old lookup by name never matched, so bending was always 0."""
import math
import pytest

pytest.importorskip("rclpy")
from ua_ibvs_sim import abscission_node_enhanced as A  # noqa: E402


def _node(key):
    n = object.__new__(A.AbscissionNodeEnhanced)
    n.anchors = {"fruit_00": {"name": "fruit_00", "id": "p00_t00_f00"}}
    n.k_knuckle, n.knuckle_key, n.bend_reference = 0.169153177, key, "zero"
    n._joint_angles = {"p00_t00_f00": (0.3, 0.4)}
    return n


def test_knuckle_moment_is_found_by_the_anchor_id():
    pd = A.PedicelData("fruit_00", "fruit_00", 2.3)
    m, th = _node("id")._get_knuckle_moment(pd)
    assert th == pytest.approx(0.5) and m == pytest.approx(0.169153177 * 0.5)


def test_knuckle_key_name_restores_the_old_lookup_that_never_matched():
    pd = A.PedicelData("fruit_00", "fruit_00", 2.3)
    assert _node("name")._get_knuckle_moment(pd) == (None, None)
    assert math.isclose(0.169153177 * 0.5, 0.0845765885)


def test_bend_is_measured_from_the_fruit_resting_angle():
    """A fruit hanging with its knuckle deflected by its own weight is not
    loaded by a picker; only the change from rest counts (bend_reference)."""
    n = _node("id")
    n.bend_reference = "rest"
    pd = A.PedicelData("fruit_00", "fruit_00", 2.3)
    pd.rest_angles = (0.3, 0.4)
    assert n._get_knuckle_moment(pd) == (pytest.approx(0.0), pytest.approx(0.0))
    n._joint_angles["p00_t00_f00"] = (0.3, 0.4 + 0.5545)
    m, th = n._get_knuckle_moment(pd)
    assert th == pytest.approx(0.5545) and m == pytest.approx(0.169153177 * 0.5545)
    n.bend_reference = "zero"
    assert n._get_knuckle_moment(pd)[1] == pytest.approx(math.hypot(0.3, 0.9545))


class _Poses:
    def __init__(self, v):
        self.v = v

    def velocity(self, name):
        return self.v.get(name), 0.004


def test_plant_counts_as_static_only_when_joints_and_fruit_are_still():
    n = object.__new__(A.AbscissionNodeEnhanced)
    n.settle_joint_vel, n.settle_fruit_vel, n._field_ready = 0.02, 0.002, False
    n._joint_vel = {"p00_t00_f00_pj1": 0.001}
    n.poses = _Poses({"fruit_00": (0.0, 0.0, 0.0)})
    assert "not ready" in n._still({"fruit_00"})
    n._field_ready = True
    assert n._still({"fruit_00"}) is None
    n._joint_vel["p00_t00_f00_abscission_x"] = 0.05
    assert "abscission_x" in n._still({"fruit_00"})
    n._joint_vel["p00_t00_f00_abscission_x"] = 0.0
    n.poses = _Poses({"fruit_00": (0.0, 0.003, 0.0)})
    assert "fruit_00" in n._still({"fruit_00"})


def test_ripeness_hook_replaces_the_bending_limit_only_for_listed_stages():
    n = _node("id")
    n.bending_lim = 0.0938
    n.anchors = {"fruit_00": {"id": "a", "ripeness": "red"},
                 "fruit_01": {"id": "b", "ripeness": "green"}}
    n.bending_by_stage = {}
    assert n._bend_limit(A.PedicelData("fruit_00", "fruit_00", 2.3)) == 0.0938
    n.bending_by_stage = {"red": 0.07}
    assert n._bend_limit(A.PedicelData("fruit_00", "fruit_00", 2.3)) == 0.07
    assert n._bend_limit(A.PedicelData("fruit_01", "fruit_01", 2.3)) == 0.0938


def test_knuckle_measurements_load_into_the_hook_as_measured(tmp_path, monkeypatch):
    import importlib.util
    import os
    import shutil
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "lkm", os.path.join(here, "..", "scripts", "load_knuckle_measurements.py"))
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    phys = tmp_path / "fruit_physics.yaml"
    shutil.copy(os.path.join(here, "..", "config", "fruit_physics.yaml"), phys)
    monkeypatch.setattr(L, "PHYS", str(phys))
    rows = ["date,cultivar,ripeness,fruit_id,wet,lever_mm,force_N,angle_deg,break_location,notes"]
    rows += ["d,bathiya,red,R%d,no,30,%.2f,90,knuckle," % (i, 3.0 + 0.1 * i) for i in range(5)]
    rows += ["d,bathiya,green,G0,no,30,4.0,90,knuckle,", "d,bathiya,red,X,no,30,9,90,calyx,"]
    c = tmp_path / "m.csv"
    c.write_text("\n".join(rows) + "\n")
    assert L.main([str(c), "--cultivar", "bathiya", "--write"]) == 0
    import yaml
    pf = yaml.safe_load(phys.read_text())["fruit_physics"]["pedicel_failure"]
    assert pf["bending_limit_by_stage_nm"] == {"red": pytest.approx(0.096)}   # median 3.2 N x 30 mm
    assert pf["bending_limit_by_stage_source"].startswith("measured: m.csv, bathiya")
    assert pf["bending_limit_nm"] == 0.0938                                   # green: n=1 < 5


class _Log:
    def __init__(self):
        self.lines = []

    def __getattr__(self, level):
        return lambda m: self.lines.append((level, m))


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m.data)


def _sim_node():
    """break_eval sim (v6 step 1): the node arms harvest::PedicelBreak and
    relays its events; the envelope itself is checked in the simulator."""
    n = _node("id")
    n.bend_reference, n.settle_mode, n.settle_s = "rest", "static", 8.0
    n.bending_lim, n.bending_by_stage, n.torsional_lim = 0.093789, {}, 0.028
    n.k_series, n.exp, n.hold_ticks, n.prefix = 6.3746, 2.0, 3, "fruit_"
    n.bend_filter_s, n.break_eval = 0.02, "sim"
    n.anchors = {"fruit_00": {"name": "fruit_00", "id": "p00_t00_f00", "detach_force_N": 2.33},
                 "fruit_01": {"name": "fruit_01", "id": "p00_t00_f01", "detach_force_N": 2.21}}
    n.tensile_lim, n.pedicels, n._pending, n.poses = 2.33, {}, {}, _Poses({})
    n.poses.position = lambda name: (0.0, 0.0, 1.0)
    n.arm_retry, n.arm_timeout, n.breaking_enabled = 1.0, 10.0, False
    n._pedicel_fruit, n._armed = None, {}
    n._arm_first = n._arm_sent = n._arm_warned = None
    n.pub_arm, n.pub_enabled, n.pub_events, n.pub_detach_metrics = _Pub(), _Pub(), _Pub(), _Pub()
    n.verify_s = 5.0
    log = _Log()
    n.get_logger = lambda: log
    n.get_clock = lambda: type("C", (), {"now": lambda s: type("T", (), {"nanoseconds": 30e9})()})()
    return n, log


def test_arm_line_carries_the_node_own_limits_in_the_plugin_order():
    n, _ = _sim_node()
    line = n._arm_line(A.PedicelData("fruit_01", "fruit_01", 2.21)).split()
    assert line[:3] == ["fruit_01", "p00_t00_f01", "rest"]
    assert [float(v) for v in line[3:9]] == pytest.approx(
        [0.169153177, 0.093789, 2.21, 6.3746, 0.028, 2.0])
    assert line[9] == "3"
    assert float(line[10]) == pytest.approx(0.02)          # bend_filter_s


def test_breaking_is_enabled_only_once_every_pedicel_fruit_is_armed():
    n, log = _sim_node()
    n._tick_sim({"fruit_00", "fruit_01"}, 20.0)
    assert n.pub_arm.msgs == [] and not n.breaking_enabled   # no summary yet
    n._on_field_summary(type("M", (), {"data": '{"records": {"fruit_00": {"outcome": "ACTIVE"}, '
                                               '"fruit_01": {"outcome": "ACTIVE"}, '
                                               '"fruit_02": {"outcome": "STATIC_CLUTTER"}}}'})())
    assert n._pedicel_fruit == {"fruit_00", "fruit_01"}
    n._tick_sim({"fruit_00", "fruit_01"}, 20.5)
    assert len(n.pub_arm.msgs) == 1 and n.pub_arm.msgs[0].count("\n") == 1
    n._on_plugin_state(type("M", (), {"data": "armed|fruit_00|rest_x=0.01|rest_y=0|joints=found"
                                              "|peak_F=0|peak_M=0.002|peak_T=0"})())
    n._tick_sim({"fruit_00", "fruit_01"}, 20.7)            # inside arm_retry: no re-send
    assert len(n.pub_arm.msgs) == 1 and not n.breaking_enabled
    n._tick_sim({"fruit_00", "fruit_01"}, 21.6)            # re-sends only the unarmed one
    assert n.pub_arm.msgs[1].split()[0] == "fruit_01" and "\n" not in n.pub_arm.msgs[1]
    n._on_plugin_state(type("M", (), {"data": "armed|fruit_01|rest_x=0|rest_y=0|joints=found"})())
    n._tick_sim({"fruit_00", "fruit_01"}, 21.7)
    assert n.breaking_enabled and n.pub_enabled.msgs == [True]
    assert n.pedicels["fruit_00"].peak_bending_nm == pytest.approx(0.002)


def test_unarmed_plugins_are_reported_after_arm_timeout_and_breaking_stays_off():
    n, log = _sim_node()
    n._pedicel_fruit = {"fruit_00"}
    n._tick_sim({"fruit_00"}, 20.0)
    n._tick_sim({"fruit_00"}, 31.0)
    assert not n.breaking_enabled
    assert any(lvl == "error" and "not armed" in m for lvl, m in log.lines)


def test_a_plugin_detach_is_relayed_as_the_node_event():
    n, _ = _sim_node()
    n._pedicel_fruit = {"fruit_00"}
    n._tick_sim({"fruit_00"}, 20.0)
    n._on_plugin_state(type("M", (), {"data": (
        "detach|fruit_00|ratio=1.0012|F=0.1|M=0.0938|T=0|F_lim=2.33|M_lim=0.093789|T_lim=0.028"
        "|stretch=0.0157|theta=0.5545|peak_F=0.1|peak_M=0.0939|peak_T=0|t=57.762"
        "|t_first_over=57.758|steps_over=3|dt=0.002")})())
    pd = n.pedicels["fruit_00"]
    assert not pd.attached and pd.detach_time == pytest.approx(57.762)
    ev = n.pub_events.msgs[0]
    assert ev.startswith("detach|fruit_00|envelope=0.10/2.33N + 0.093800/0.093789Nm")
    assert "|eval=sim|" in ev and "steps_over=3" in ev and "t_first_over=57.7580s" in ev


def test_plugin_state_lines_parse_into_kind_fruit_and_fields():
    assert A.parse_plugin_state("armed|fruit_03|rest_x=0.1|joints=found") == (
        "armed", "fruit_03", {"rest_x": "0.1", "joints": "found"})
    assert A.parse_plugin_state("attached|fruit_03") == ("attached", "fruit_03", {})


def test_a_lost_detach_event_is_recovered_from_the_severed_replay():
    """plantfix/base_v3: the one-off detach message was lost; the plugin's
    severed replay now repeats the record and the node relays it."""
    n, log = _sim_node()
    n._pedicel_fruit = {"fruit_00"}
    n._tick_sim({"fruit_00"}, 20.0)
    n._on_plugin_state(type("M", (), {"data": (
        "severed|fruit_00|ratio=1.0012|F=0.1|M=0.0938|T=0|F_lim=2.33|M_lim=0.093789|T_lim=0.028"
        "|stretch=0.0157|theta=0.5545|peak_F=0.1|peak_M=0.0939|peak_T=0|t=57.762"
        "|t_first_over=57.758|steps_over=3|dt=0.002")})())
    assert not n.pedicels["fruit_00"].attached
    assert n.pub_events.msgs[0].startswith("detach|fruit_00|") and "t_exact=57.7620s" in n.pub_events.msgs[0]
    assert any(lvl == "warn" and "recovered" in m for lvl, m in log.lines)
    n._on_plugin_state(type("M", (), {"data": "severed|fruit_00|ratio=1.0012|t=57.762"})())
    assert len(n.pub_events.msgs) == 1                   # replays do not repeat it
