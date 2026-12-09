"""grasp_force: policy formulas and the closed-loop controller against a 1-D
plant (damped fingers, a rigid fruit that stops them, friction-limited slip)."""
from pathlib import Path
import dataclasses
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parents[1] / "sim" / "ua_ibvs_sim"
sys.path[:0] = [str(ROOT), str(SIM)]
from ua_ibvs_sim import fruit_model as M  # noqa: E402
from visual_servo_control import grasp_force as GF  # noqa: E402

BIO = (ROOT.parents[1] / "sim" / "tomato_plantation_description" / "config"
       / "tomato_biophysics.yaml")
CFG = ROOT / "config" / "grasp_force.yaml"
PAD_W = 0.008
EFFORT_LIMIT = 6.0
OPEN = 0.0405


@pytest.fixture(scope="module")
def table():
    return M.load_table(str(BIO))


@pytest.fixture
def cfg():
    return GF.GraspConfig.from_yaml(str(CFG))


def fruit(table, stage="red", cultivar="truss_tov", seed=0):
    return M.sample_fruit(table, np.random.default_rng(seed), "f", cultivar, stage)


class Plant:
    """Fingers with damping b and Coulomb friction f0 close on a rigid fruit.
    Holding: the fruit slips at slip_v whenever 2 mu F < m (g + a)."""

    def __init__(self, spec, b=2.0, f0=0.2, pad_half=0.003, a=0.0, dt=0.005,
                 slip_v=0.02, fruit_present=True):
        self.s, self.b, self.f0, self.dt, self.a, self.slip_v = spec, b, f0, dt, a, slip_v
        self.contact_pos = spec.r_equatorial_m + pad_half if fruit_present else -1.0
        self.pos = [OPEN, OPEN]
        self.t = 0.0
        self.dropout = 0
        self.slipped = 0.0

    def step(self, eff, ctl_holding):
        vel = []
        for i, e in enumerate(eff):
            drive = e + (self.f0 if e < 0 else -self.f0) if abs(e) > self.f0 else 0.0
            v = drive / self.b
            p = min(OPEN, self.pos[i] + v * self.dt)
            if p < self.contact_pos:
                p, v = self.contact_pos, 0.0
            self.pos[i] = max(0.0, p)
            vel.append(v)
        touching = all(abs(p - self.contact_pos) < 1e-9 for p in self.pos)
        F = -max(eff) - self.f0 if touching else 0.0
        slip = 0.0
        if touching and ctl_holding:
            need = self.s.mass_kg * (GF.G + self.a)
            if 2 * self.s.mu * max(F, 0.0) < need:
                slip = self.slip_v
                self.slipped += slip * self.dt
        c = touching and self.dropout == 0
        if self.dropout:
            self.dropout -= 1
        self.t += self.dt
        return GF.Obs(self.t, self.pos[0], self.pos[1], vel[0], vel[1], c, c, slip)


def run(ctl, plant, seconds):
    eff = (ctl.cfg.open_force_n, ctl.cfg.open_force_n)
    for _ in range(int(seconds / plant.dt)):
        o = plant.step(eff, ctl.holding)
        eff = ctl.step(o)
    return o


# ------------------------------------------------------------------ config
def test_config_yaml_loads_every_field(cfg):
    assert cfg.safety_factor == 1.5 and cfg.contact_confirm_samples == 3


def test_config_rejects_unknown_key():
    with pytest.raises(KeyError):
        GF.GraspConfig.from_dict({"safty_factor": 1.0})


# ------------------------------------------------------------------ policy
def test_nominal_plan_targets_required_force_under_ceiling(table, cfg):
    s = fruit(table, "red")
    p = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT)
    assert p.strategy == "nominal"
    assert p.force_required_n == pytest.approx(
        cfg.safety_factor * s.mass_kg * (GF.G + cfg.accel_nominal_mps2) / (2 * s.mu))
    assert p.force_required_n <= p.force_target_n <= p.force_ceiling_n


def test_ceiling_never_exceeds_effort_limit_or_damage_limits(table, cfg):
    for st in M.STAGES:
        s = fruit(table, st)
        p = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT)
        assert p.force_ceiling_n <= EFFORT_LIMIT + 1e-9
        assert M.hertz_pad_contact(p.force_ceiling_n, s, PAD_W).p_peak_Pa < s.p_bruise_Pa
        assert p.force_ceiling_n < s.F_crush_N


def test_unsafe_at_nominal_accel_slows_down_instead_of_squeezing(table, cfg):
    s = fruit(table, "red")
    ceiling = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT).force_ceiling_n
    # mu chosen so the ceiling holds the fruit at an acceleration midway
    # between accel_min and nominal: unsafe at nominal, safe when slowed.
    a_mid = 0.5 * (cfg.accel_min_mps2 + cfg.accel_nominal_mps2)
    mu = cfg.safety_factor * s.mass_kg * (GF.G + a_mid) / (2 * ceiling)
    slick = M.FruitSpec(**dict(s.as_dict(), mu=mu))
    p = GF.plan_grasp(slick, PAD_W, cfg, EFFORT_LIMIT)
    assert p.strategy == "slow", p.reason
    assert p.accel_mps2 == pytest.approx(a_mid)
    assert p.force_target_n == pytest.approx(p.force_ceiling_n)
    assert p.force_required_n == pytest.approx(p.force_ceiling_n, rel=1e-6)


def test_hopeless_grasp_is_declined_not_forced(table, cfg):
    s = fruit(table, "red")
    ice = M.FruitSpec(**dict(s.as_dict(), mu=0.01))
    p = GF.plan_grasp(ice, PAD_W, cfg, EFFORT_LIMIT)
    assert p.strategy == "decline" and p.force_target_n == 0.0
    with pytest.raises(ValueError):
        GF.GraspController(cfg, OPEN).grasp(0.0, p)


def test_low_confidence_plans_for_softest_plausible_stage(table, cfg):
    s = fruit(table, "turning")
    sure, _ = GF.conservative_estimate(table, s, {"turning": 0.9, "red": 0.1}, 0.9, cfg)
    unsure, why = GF.conservative_estimate(table, s, {"turning": 0.5, "red": 0.5}, 0.5, cfg)
    assert sure.stage == "turning" and unsure.stage == "red" and "CONSERVATIVE" in why
    assert GF.plan_grasp(unsure, PAD_W, cfg, EFFORT_LIMIT).force_ceiling_n < \
        GF.plan_grasp(sure, PAD_W, cfg, EFFORT_LIMIT).force_ceiling_n


def test_posterior_set_ignores_negligible_stages_but_keeps_real_ones(table, cfg):
    """QDA never gives exactly 0: a 1e-6 red must not make every unsure fruit red."""
    s = fruit(table, "green")
    probs = {"green": 0.6, "breaker": 0.399, "red": 0.001}
    tight, why = GF.conservative_estimate(table, s, probs, 0.6, cfg)
    assert tight.stage == "breaker" and "breaker" in why
    assert tight.mass_kg >= s.mass_kg * (1 + cfg.size_error_margin) ** 3 * 0.999
    wide, _ = GF.conservative_estimate(table, s, {"green": 0.5, "breaker": 0.3, "red": 0.2},
                                       0.5, cfg)
    assert wide.stage == "red"
    legacy = dataclasses.replace(cfg, conservative_mode="any_probability")
    old, _ = GF.conservative_estimate(table, s, probs, 0.6, legacy)
    assert old.stage == "red"


# -------------------------------------------------------------- controller
def test_closes_confirms_contact_ramps_and_holds(table, cfg):
    s = fruit(table, "red")
    plan = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT)
    ctl = GF.GraspController(cfg, OPEN)
    ctl.grasp(0.0, plan)
    plant = Plant(s)
    run(ctl, plant, 3.0)
    states = [r[1] for r in ctl.log]
    assert states[:3] == ["CLOSING", "SQUEEZE", "HOLD"]
    assert ctl.F_cmd == pytest.approx(plan.force_target_n)
    assert ctl.peak_cmd <= plan.force_ceiling_n + 1e-9


def test_slip_retightens_within_ceiling(table, cfg):
    s = fruit(table, "green")
    plan = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT, accel_mps2=0.0)
    ctl = GF.GraspController(cfg, OPEN)
    ctl.grasp(0.0, plan)
    plant = Plant(s)
    run(ctl, plant, 2.0)
    assert ctl.state == "HOLD"
    plant.a = 25.0                      # sudden acceleration beyond the plan
    run(ctl, plant, 3.0)
    assert ctl.slip_events >= 1
    assert ctl.peak_cmd <= plan.force_ceiling_n + 1e-9
    assert any(r[1] == "RETIGHTEN" for r in ctl.log)


def test_slip_with_no_headroom_reports_slip_at_ceiling(table, cfg):
    s = fruit(table, "red")
    plan = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT)
    ctl = GF.GraspController(cfg, OPEN)
    ctl.grasp(0.0, plan)
    plant = Plant(s)
    run(ctl, plant, 2.0)
    plant.a = 500.0
    run(ctl, plant, 5.0)
    assert ctl.state == "SLIP_AT_CEILING"
    assert ctl.F_cmd == pytest.approx(plan.force_ceiling_n)


def test_contact_dropout_hysteresis(table, cfg):
    s = fruit(table, "red")
    ctl = GF.GraspController(cfg, OPEN)
    ctl.grasp(0.0, GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT))
    plant = Plant(s)
    run(ctl, plant, 2.0)
    plant.dropout = cfg.contact_lost_samples - 2
    run(ctl, plant, 0.5)
    assert ctl.holding
    plant.dropout = cfg.contact_lost_samples + 5
    run(ctl, plant, 0.5)
    assert ctl.state == "DROPPED"


def test_empty_jaw_reports_no_contact(table, cfg):
    s = fruit(table, "red")
    ctl = GF.GraspController(cfg, OPEN)
    ctl.grasp(0.0, GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT))
    run(ctl, Plant(s, fruit_present=False), 6.0)
    assert ctl.state == "NO_CONTACT"


def test_release_opens(table, cfg):
    s = fruit(table, "red")
    ctl = GF.GraspController(cfg, OPEN)
    ctl.grasp(0.0, GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT))
    plant = Plant(s)
    run(ctl, plant, 2.0)
    ctl.release(plant.t)
    run(ctl, plant, 2.0)
    assert ctl.state == "OPEN"


def test_joint_friction_is_compensated_so_pad_force_equals_command(table, cfg):
    s = fruit(table, "red")
    plan = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT)
    ctl = GF.GraspController(cfg, OPEN, joint_friction_n=0.2)
    ctl.grasp(0.0, plan)
    run(ctl, Plant(s, f0=0.2), 3.0)
    assert ctl.state == "HOLD"
    effort = -ctl.step(Plant(s, f0=0.2).step((0, 0), True))[0]
    # the plant's pad force is effort - f0; it must equal the planned force
    assert effort - 0.2 == pytest.approx(plan.force_target_n)


def test_decline_when_even_static_hold_exceeds_ceiling(table, cfg):
    s = fruit(table, "red")
    p = GF.plan_grasp(M.FruitSpec(**dict(s.as_dict(), mu=0.05)), PAD_W, cfg, EFFORT_LIMIT)
    assert p.strategy == "decline" and "holding still" in p.reason and p.accel_mps2 == 0.0


# ---------------------------------------------- v4: support, neighbour, profile
def wet_red_truss(table):
    """The median v3 decline: red truss, wet (mu 0.34), ~124 g."""
    for seed in range(200):
        s = M.sample_fruit(table, np.random.default_rng(seed), "f", "truss_tov", "red", wet=True)
        if s.mass_kg > 0.12:
            return s
    raise AssertionError("no heavy red truss drawn")


def test_grasp_loads_reduce_to_side_grasp_at_zero_roll():
    for a in (0.0, 1.0, 6.0):
        T, N = GF.grasp_loads(0.1, a, 0.0)
        assert T == pytest.approx(0.1 * (GF.G + a))
        assert N == 0.0
    T, N = GF.grasp_loads(0.1, 3.0, np.pi / 2)
    assert T == pytest.approx(0.3, abs=1e-12)      # only the transport inertia
    assert N == pytest.approx(0.1 * (GF.G + 3.0))   # the whole weight, normal


def test_support_grasp_takes_a_side_grasp_decline(table, cfg):
    s = wet_red_truss(table)
    side = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT, accel_mps2=1.0)
    assert side.strategy == "decline"               # not executable -> still declined
    sup = GF.plan_grasp(s, PAD_W, cfg, EFFORT_LIMIT, accel_mps2=1.0, support_ok=True)
    assert sup.strategy == "support" and sup.roll_deg == cfg.support_roll_deg
    T, N = GF.grasp_loads(s.mass_kg, sup.accel_mps2, np.radians(sup.roll_deg))
    assert sup.force_target_n >= cfg.safety_factor * T / (2 * s.mu) - 1e-9
    ceiling = M.force_ceiling(s, PAD_W, cfg.ceiling_margin)
    # the LOWER pad carries squeeze + weight and must stay under the bruise ceiling
    assert sup.force_target_n + N <= ceiling + 1e-9
    assert sup.force_ceiling_n == pytest.approx(ceiling - N)


def test_old_fallback_list_keeps_phase5_behaviour(table, cfg):
    s = wet_red_truss(table)
    old = dataclasses.replace(cfg, fallback_strategies=("slow",))
    assert GF.plan_grasp(s, PAD_W, old, EFFORT_LIMIT, 1.0, support_ok=True).strategy == "decline"


def test_neighbour_softer_plans_the_riper_runner_up(table, cfg):
    s = fruit(table, "pink")
    probs = dict.fromkeys(M.STAGES, 0.0)
    probs.update(pink=0.85, light_red=0.15)
    spec, why = GF.conservative_estimate(table, s, probs, 0.85, cfg)
    assert spec.stage == "light_red" and why.startswith("NEIGHBOUR-SOFTER")
    probs.update(light_red=0.0, turning=0.15)      # runner-up is FIRMER: no change
    assert GF.conservative_estimate(table, s, probs, 0.85, cfg)[0].stage == "pink"
    off = dataclasses.replace(cfg, neighbour_softer=False)
    probs.update(turning=0.0, light_red=0.15)
    assert GF.conservative_estimate(table, s, probs, 0.85, off)[0].stage == "pink"


def test_profile_step_bounds_every_tick_and_arrives():
    """However late the ticks, speed changes by at most 2 a dt_nominal per tick
    and the move ends within 5 mm of the target at rest (v3 slip cause, Task 2)."""
    rng = np.random.default_rng(0)
    a, vmax, dt_nom, dist = 6.0, 0.4, 0.01, 0.05
    x, v, steps, dt = 0.0, 0.0, [], dt_nom
    for _ in range(2000):
        v_new = GF.profile_step(v, dist - x, a, vmax, dt_nom, dt)
        steps.append(abs(v_new - v))
        v = v_new
        dt = rng.uniform(0.01, 0.05)                # ticks 1-5x late
        x += v * dt
        if v == 0.0 and x > 0:
            break
    assert max(steps) <= 2 * a * dt_nom + 1e-12      # max_step_ticks = 2
    assert v == 0.0 and dist - 0.005 <= x <= dist + 0.005


# ---------------------------------------------------------------- fruit_bench
# Regression tests for bench faults found in v4 (Task 2 / 3b). The Bench node
# is built without __init__ and its ROS I/O replaced by stubs, so these run
# without a simulator.
def _bench(params=None):
    pytest.importorskip("rclpy")
    import threading
    from visual_servo_control import fruit_bench as FB
    b = object.__new__(FB.Bench)
    clock = {"t": 0.0}
    b._lock = threading.Lock()
    b.now = lambda: clock["t"]
    b.sleep_sim = lambda dt: clock.__setitem__("t", clock["t"] + dt)
    b.efforts = lambda *a: None
    b.cfg = GF.GraspConfig()
    b.p = (params or {}).__getitem__
    b.pooled = False
    b.pool_combined = False
    b.get_logger = lambda: type("L", (), {"warn": lambda *a: None, "info": lambda *a: None})()
    return FB, b, clock


def test_selftest_catches_a_dead_roll_controller():
    """fruit_v4_ab c4_support: in one fresh world the roll joint stayed at 0 rad
    on every command and two support grasps became BENCH_FAULTs. The world
    self-test must now catch that before any trial runs."""
    FB, b, _ = _bench()
    b.jaw_open_fault = lambda: None
    b.pub = {FB.W.ROLL_JOINT: object()}
    b.roll_to = lambda deg, **k: "jaw roll stuck at 0 rad" if deg else None
    assert "roll stuck" in b.jaw_selftest()
    b.roll_to = lambda deg, **k: None
    assert b.jaw_selftest() is None
    b.pub = {}                       # no roll joint: jaw check only, as before
    assert b.jaw_selftest() is None


def test_perceiving_the_grasp_fruit_spawns_no_copy():
    """v3: 26 trials ran beside a leftover perception copy. With
    perceive_grasp_fruit the camera sees the grasp fruit itself: perceive()
    must neither spawn nor remove a model."""
    FB, b, _ = _bench()
    calls = []
    b.spawn = lambda *a, **k: calls.append("spawn") or (True, "", 0)
    b.unspawn = lambda *a: calls.append("unspawn")
    b.empty_scene_fault = lambda: calls.append("empty_check")
    b.move_carriage_x = lambda *a, **k: None
    b.wait_frame = lambda *a, **k: None          # no frame: perceive gives up
    b.pcfg = {"jaw_retract_m": 0.12}
    est, why = b.perceive(0, None, None, (0, 0, 0), spawned=True)
    assert est is None and "no stable fruit frame" in why
    assert calls == []


def test_carriage_pos_extrapolates_the_stamped_pose():
    """fruit_v4_check_n1 trial 145: closing moves on late joint_state overshot
    by 39 mm. carriage_pos is the sim-stamped jaw pose advanced by the command
    velocity over the sample's age, capped at 0.1 s."""
    FB, b, clock = _bench()
    b.jaw_hist = [(1.00, (0.10, 0.0, FB.W.JAW_Z0 + 0.02))]
    b.cmd_v = (0.2, -0.1)
    clock["t"] = 1.05
    x, z = b.carriage_pos()
    assert x == pytest.approx(0.10 + 0.2 * 0.05) and z == pytest.approx(0.02 - 0.1 * 0.05)
    clock["t"] = 3.0                              # stale sample: age capped
    x, _ = b.carriage_pos()
    assert x == pytest.approx(0.10 + 0.2 * 0.1)


def test_missing_fruit_pose_stream_is_a_bench_fault_not_a_drop():
    """fruit_v4_ab c3_pad12: in one world the fruit's stamped pose never
    arrived and 10 HELD grasps were scored as drops (fruit 1e9 m from jaw).
    open_and_spawn must refuse such a world instead."""
    FB, b, _ = _bench({"open_s": 0.1, "settle_s": 0.1, "require_fruit_pose": True,
                       "fruit_pose_timeout_s": 0.5})
    from ua_ibvs_sim import fruit_model as M_
    spec = M_.sample_fruit(M_.load_table(str(BIO)), np.random.default_rng(0), "bf_00001",
                           "truss_tov", "red", wet=True)
    removed = []
    b.jaw_open_fault = lambda: None
    b.mu_floor = 0.8
    b.spawn_retries = 0
    b.need_recycle = ""
    b.spawn = lambda *a, **k: (True, "", 0)
    b.unspawn = lambda *a: removed.extend(a)
    b.rel_hist, b.fruit_pending, b.fruit_hist = [], [], (None, None)
    b.rel_now = lambda: None
    ok, why = b.open_and_spawn(1, spec, np.zeros(3), False)
    assert not ok and why.startswith("bench: no stamped fruit pose")
    assert b.need_recycle and set(removed) == {"bf_00001", "bp_1"}
    b.rel_now = lambda: np.zeros(3)                  # stream present: proceeds
    assert b.open_and_spawn(1, spec, np.zeros(3), False) == (True, "")


def _retry_bench(monkeypatch, outcomes, need_recycle_on_fault=False):
    FB, b, _ = _bench({"retry_infra_faults": True, "tracemalloc_every": 0,
                       "mem_probe_every": 0})
    monkeypatch.setattr(FB.rclpy, "ok", lambda: True)
    b.retry_raw, b.retry_pending, b.need_recycle = {}, None, ""
    b.seed_used, b.world_trial, b.levels = 42, 0, {"slow": 1.0}
    b.pad_material, b.pad_w = "rubber", 0.008
    b.resources = lambda: {}
    b.get_logger = lambda: type("L", (), {"warn": lambda *a: None, "info": lambda *a: None})()
    calls = []

    def run_trial(idx, *a):
        calls.append(idx)
        st = outcomes[idx].pop(0)
        if st == "BENCH_FAULT" and need_recycle_on_fault:
            b.need_recycle = "x"
        return dict(final_state=st, success=st == "HOLD", failure_reason="")
    b.run_trial = run_trial
    written = []

    class Wr:
        def writerow(self, r):
            written.append(r)
    trials = [dict(idx=i, spec=type("S", (), {"cultivar": "c", "stage": "red", "wet": True})(),
                   level="slow", lighting=None) for i in sorted(outcomes)]
    return FB, b, trials, calls, written, Wr()


def test_infra_fault_is_retried_once_with_the_same_trial(monkeypatch):
    FB, b, trials, calls, written, w = _retry_bench(monkeypatch,
        {0: ["HOLD"], 1: ["BENCH_FAULT", "HOLD"], 2: ["SPAWN_FAILED", "SPAWN_FAILED"]})
    rows = b.run_trials(trials, w, type("F", (), {"flush": lambda s: None})())
    assert calls == [0, 1, 1, 2, 2]
    assert [r["final_state"] for r in rows] == ["HOLD", "HOLD", "SPAWN_FAILED"]
    assert rows[1]["retried"] and rows[1]["raw_final_state"] == "BENCH_FAULT"
    assert rows[2]["retried"] and len(written) == 3          # second fault is the result


def test_infra_fault_needing_a_new_world_is_held_for_the_next_world(monkeypatch):
    FB, b, trials, calls, written, w = _retry_bench(monkeypatch,
        {0: ["BENCH_FAULT", "HOLD"], 1: ["HOLD"]}, need_recycle_on_fault=True)
    rows = b.run_trials(trials, w, type("F", (), {"flush": lambda s: None})())
    assert rows == [] and b.retry_pending["idx"] == 0 and 0 in b.retry_raw
    b.need_recycle = ""
    rows = b.run_trials(trials, w, type("F", (), {"flush": lambda s: None})())
    assert [r["final_state"] for r in rows] == ["HOLD", "HOLD"] and rows[0]["retried"]


def test_report_shows_raw_and_retried_outcomes():
    from visual_servo_control import fruit_report as R
    base = dict(in_scope="True", bruised="False", crushed="False", slipped="False",
                dropped="False", strategy="nominal")
    rows = [dict(base, final_state="HOLD", success="True"),
            dict(base, final_state="HOLD", success="True", retried="True",
                 raw_final_state="BENCH_FAULT", raw_failure_reason="bench: x"),
            dict(base, final_state="BENCH_FAULT", success="False")]
    g = R.grasp_summary(rows)
    assert g["grasp_success"] == pytest.approx(2 / 3) and g["n_bench_fault"] == 1
    assert g["raw_grasp_success"] == pytest.approx(1 / 3) and g["raw_n_bench_fault"] == 2
    assert g["n_retried"] == 1


def _pool_specs(n=40, step=0.0):
    from ua_ibvs_sim import fruit_model as M_
    t = M_.load_table(str(BIO))
    rng = np.random.default_rng(5)
    return [M_.sample_fruit(t, rng, "bf_%05d" % i, "truss_tov", st, wet=w, d_step_mm=step)
            for i in range(n) for st, w in (("red", True),)]


def test_pool_preloads_each_trial_fruit_exactly():
    pytest.importorskip("rclpy")
    from visual_servo_control import fruit_bench as FB
    specs = _pool_specs(10)
    pool = FB.FruitPool(specs)
    assert len(pool.order) == len(specs)             # one model per trial, no sharing
    names = set()
    for s in specs:
        v, ped = pool.variant(s)
        assert FB.POOL_MODEL.fullmatch(v.name) and FB.POOL_MODEL.fullmatch(ped)
        assert dict(v.as_dict(), name=s.name) == s.as_dict()    # identical but for the name
        names |= {v.name, ped}
    assert len(names) == 2 * len(specs)
    import yaml as Y
    sdf, br = pool.sdf(0.8), Y.safe_load(pool.bridge_yaml())
    assert len(br) == len(pool.order) == len({e["ros_topic_name"] for e in br})
    assert all(e["lazy"] is True and e["direction"] == "GZ_TO_ROS" for e in br)
    for k in pool.order:
        assert pool.odom_topic(pool.var[k].name) in sdf
    # each pedestal is the per-trial bp_ one: top at the fruit's bottom
    for s in specs:
        _, ped = pool.variant(s)
        assert pool.ped_h[ped] == FB.W.JAW_Z0 - s.r_equatorial_m


def test_pool_parks_behind_the_camera_and_apart():
    pytest.importorskip("rclpy")
    from visual_servo_control import fruit_bench as FB
    pool = FB.FruitPool(_pool_specs(30))
    pts = [pool.park_fruit(pool.var[k].name) for k in pool.order] + \
          [pool.park_ped(pool.peds[k]) for k in pool.order]
    xy = np.array([p[:2] for p in pts])
    assert (xy[:, 0] >= 1.0).all()                   # camera at x 0.2 looks along -x
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy))
    assert d.min() >= 0.25 - 1e-9


def test_pool_place_proves_the_placement(monkeypatch):
    FB, b, _ = _bench({"settle_s": 0.1, "fruit_pose_timeout_s": 0.3, "pool_place_tol_m": 0.005,
                       "pool_stream_timeout_s": 0.5})
    specs = _pool_specs(5)
    b.pool = FB.FruitPool(specs)
    spec, b.pool_ped = b.pool.variant(specs[0])
    b.rel_hist, b.fruit_pending, b.fruit_hist = [], [], (None, None)
    b.need_recycle, b.pool_sub = "", None
    b._pool_subscribe = lambda n: None
    parked = []
    b.pool_park = lambda: parked.append(1)
    calls = []
    monkeypatch.setattr(FB.gz_services, "call",
                        lambda *a, **k: calls.append(a[0]) or (True, "data: true"))
    jc = np.array([0.0, 0.0, FB.W.JAW_Z0])
    b.rel_now = lambda: np.zeros(3)
    b.fruit_pos = lambda n: jc + [0, 0, 0.001]
    assert b.pool_place(spec, jc, False) == (True, "")
    assert any("set_pose_vector" in c for c in calls)
    assert not any(c.endswith(("/create", "/remove")) for c in calls)   # no spawn, no remove
    b.fruit_pos = lambda n: jc + [0.02, 0, 0]                  # fruit not where placed
    ok, why = b.pool_place(spec, jc, False)
    assert not ok and "from the jaw centre" in why and b.need_recycle and parked
    # no odometry from the parked fruit: nothing is moved in
    calls.clear()
    b.need_recycle = ""
    b.fruit_pos = lambda n: None
    ok, why = b.pool_place(spec, jc, False)
    assert not ok and "parked" in why and b.need_recycle
    assert not any("set_pose_vector" in c for c in calls)


def _pt(k, n=24, slip=0.0):
    from visual_servo_control import fruit_report as R
    return dict(n=n, success=k / n, success_ci95=R.wilson(k, n), declines=0, slip=slip,
                slip_ci95=(0, 0), bruise=0.0, bench_faults=0, robot_cycle_med_s=6.0)


def test_break_even_is_where_success_crosses_95_percent():
    from visual_servo_control import fruit_report as R
    pts = {0.15: _pt(6), 0.20: _pt(18), 0.25: _pt(24), 0.30: _pt(24), 0.34: _pt(24)}
    est, (lo, hi) = R.break_even(pts)
    assert hi == 0.25 and lo == 0.20                 # 18/24: Wilson upper < 0.95
    assert 0.20 < est < 0.25
    # a slip-gate failure at a higher mu breaks the passing run above it
    pts[0.30] = _pt(24, slip=0.05)
    assert R.break_even(pts)[1][1] == 0.34
    assert R.break_even({0.3: _pt(10)}) == (None, (None, None))


def test_measured_mu_verdict(tmp_path):
    import yaml
    from visual_servo_control import fruit_report as R
    sw = {"support": dict(pad_material="rubber", hardware="none (software)", dry_mu=0.68,
                          points={0.2: _pt(10), 0.25: _pt(24), 0.34: _pt(24)},
                          break_even_mu=0.24, break_even_bracket=[0.2, 0.25])}
    y = tmp_path / "bio.yaml"
    def write(mu, low):
        y.write_text(yaml.safe_dump({"fruit_handling": {"friction": {
            "use_measured": True, "measured": {"rubber": {"wet": {"red": dict(
                mu=mu, sd=0.01, n=5, ci95_low=low, source="measured")}}}}}}))
    write(0.40, 0.38)
    assert "PASS" in R.friction_decision(sw, str(y))[1]
    write(0.18, 0.16)
    assert "FAIL" in R.friction_decision(sw, str(y))[1]
    write(0.24, 0.22)
    assert "INCONCLUSIVE" in R.friction_decision(sw, str(y))[1]


def test_two_speed_approach_is_one_move_with_a_speed_switch(monkeypatch):
    """fruit_v5_smoke: as two moves, the fast leg crept into its intermediate
    stop (P tail) and the approach took 2.3 s vs 2.73 s single-speed. One move
    with a speed limit that drops at slow_from_x must never exceed the slow
    speed inside the zone and must finish faster than the two-move version."""
    FB, b, clock = _bench({"control_rate_hz": 100.0})
    monkeypatch.setattr(FB.rclpy, "ok", lambda: True)
    st = {"x": -0.12, "v": 0.0, "log": []}
    b.vel = lambda vx, vz: st.__setitem__("v", vx)

    def sleep(dt):
        st["x"] += st["v"] * dt
        st["log"].append((st["x"], st["v"]))
        clock["t"] += dt
    b.sleep_sim = sleep
    b.carriage_pos = lambda: (st["x"], 0.0)
    x_slow = -(0.03 + 0.03)
    t0 = clock["t"]
    b.move_carriage_x(0.0, 0.15, timeout_s=20.0, slow_from_x=x_slow, slow_speed=0.05)
    one = clock["t"] - t0
    assert abs(st["x"]) < 5e-4
    assert all(abs(v) <= 0.05 + 1e-12 for x, v in st["log"] if x > x_slow + 0.15 / 100)
    st.update(x=-0.12, v=0.0, log=[])
    t0 = clock["t"]
    b.move_carriage_x(x_slow, 0.15, timeout_s=20.0)
    b.move_carriage_x(0.0, 0.05, timeout_s=20.0)
    assert one < clock["t"] - t0 - 0.3


def test_goal_check_still_runs_beside_the_sweep_goals():
    """v5: a second module-level GOALS in fruit_report shadowed the suite's
    goal table and every suite report crashed in goal_check."""
    from visual_servo_control import fruit_report as R
    base = dict(in_scope="True", bruised="False", crushed="False", slipped="False",
                dropped="False", strategy="nominal", final_state="HOLD", success="True")
    g = R.grasp_summary([base, dict(base)])
    out = R.goal_check(g, {})
    assert out["grasp_success"]["met"] is True


def test_sleep_sim_raises_on_a_frozen_clock_and_stops_the_carriage(monkeypatch):
    FB, b, _ = _bench({})
    monkeypatch.setattr(FB.rclpy, "ok", lambda: True)
    b.now = lambda: 12.0                                  # /clock frozen in the node
    sent = []
    b.vel = lambda vx, vz: sent.append((vx, vz))
    with pytest.raises(RuntimeError, match="sim time stuck"):
        FB.Bench.sleep_sim(b, 1.0, stall_wall_s=0.05)
    assert sent == [(0.0, 0.0)]


def test_pool_subscription_has_its_own_callback_group():
    FB, b, _ = _bench({})
    b.pool = FB.FruitPool(_pool_specs(2))
    b.pool_sub = None
    got = {}
    b.create_subscription = lambda *a, **k: got.update(k) or object()
    b._pool_subscribe("pf_00000")
    assert isinstance(got.get("callback_group"), FB.MutuallyExclusiveCallbackGroup)


def test_spin_survives_a_destroyed_subscription(monkeypatch):
    pytest.importorskip("rclpy")
    from visual_servo_control import fruit_bench as FB
    calls = []

    class Ex:
        _is_shutdown = False

        def spin_once(self, timeout_sec):
            calls.append(1)
            if len(calls) == 1:
                raise FB.InvalidHandle("cannot use Destroyable because destruction was requested")
            if len(calls) == 3:
                self._is_shutdown = True
    monkeypatch.setattr(FB.rclpy, "ok", lambda: True)
    b = type("B", (), {"spin_invalid": 0})()
    FB._spin(Ex(), b)
    assert len(calls) == 3 and b.spin_invalid == 1


def _pose_array(stamp, xyz):
    from geometry_msgs.msg import Pose, PoseArray
    m = PoseArray()
    m.header.stamp.sec, m.header.stamp.nanosec = int(stamp), int((stamp % 1) * 1e9)
    for x, y, z in xyz:
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
        m.poses.append(p)
    return m


def test_combined_pool_poses_map_by_park_position_and_join_only_the_current_fruit():
    FB, b, clk = _bench({"pool_stream_timeout_s": 0.5})
    import collections as C
    b.pool = FB.FruitPool(_pool_specs(3), combined=True)
    b.pool_combined, b.pool_idx, b.pool_msg = True, {}, None
    b.fruit_pending, b.jaw_hist, b.rel_hist = C.deque(), C.deque(), C.deque()
    b.fruit_hist, b.current_fruit = (None, None), None
    names = [b.pool.var[k].name for k in b.pool.order]
    parks = [b.pool.park_fruit(n) for n in names]
    # the jaw entry first, then the fruit models in a shuffled order, then links
    order = [2, 0, 1]
    xyz = [(0, 0, 0.3)] + [parks[i] for i in order] + [parks[i] for i in order]
    b.now = lambda: 5.0
    b._on_pool_poses(_pose_array(4.9, xyz))
    assert b.pool_map() is None
    assert b.pool_idx == {names[2]: 1, names[0]: 2, names[1]: 3}
    # only the current fruit's entry enters the stamped fruit stream
    b.current_fruit = names[0]
    b._join = lambda: None
    b._on_pool_poses(_pose_array(4.95, xyz))
    assert len(b.fruit_pending) == 1 and np.allclose(b.fruit_pending[0][1], parks[0])
    # a late message from the previous world (stamp ahead of the clock) is dropped
    b._on_pool_poses(_pose_array(300.0, xyz))
    assert len(b.fruit_pending) == 1 and b.pool_msg[0] == 4.95


def test_combined_pool_map_refuses_a_missing_fruit():
    FB, b, _ = _bench({"pool_stream_timeout_s": 0.5})
    b.pool = FB.FruitPool(_pool_specs(2), combined=True)
    b.pool_combined, b.pool_idx = True, {}
    b.now = lambda: 5.0
    b.pool_msg = (4.9, _pose_array(4.9, [(0, 0, 0.3), b.pool.park_fruit("pf_00000")]))
    why = b.pool_map()
    assert why and "pf_00001 not found" in why and "> 0.020 m" in why


def test_combined_pool_bridges_one_stamped_topic_and_no_fruit_plugins():
    pytest.importorskip("rclpy")
    import yaml as Y
    from visual_servo_control import fruit_bench as FB
    pool = FB.FruitPool(_pool_specs(4), combined=True)
    br = Y.safe_load(pool.bridge_yaml())
    assert len(br) == 1 and br[0]["ros_type_name"] == "geometry_msgs/msg/PoseArray"
    assert br[0]["gz_topic_name"].endswith("/dynamic_pose/info") and not br[0].get("lazy")
    assert "OdometryPublisher" not in pool.sdf(0.8) and "odometry" not in pool.sdf(0.8).lower()
    sdf = FB.W.world_sdf(FB.W.jaw_from_urdf(FB.xacro_urdf()), 0.1, 0.5, 0.5,
                         dynamic_pose_hz=FB.W.POSE_HZ)
    assert "<dynamic_pose_hertz>%g</dynamic_pose_hertz>" % FB.W.POSE_HZ in sdf
    assert "dynamic_pose_hertz" not in FB.W.world_sdf(FB.W.jaw_from_urdf(FB.xacro_urdf()),
                                                       0.1, 0.5, 0.5)


def test_world_start_lock_serialises_and_spaces_starts(tmp_path):
    FB, b, _ = _bench({"world_start_lock": True, "world_start_gap_s": 0.3,
                       "world_start_lock_path": str(tmp_path / "lock")})
    import time as T
    t0 = T.time()
    with FB._StartLock(b) as a:
        pass
    with FB._StartLock(b) as c:
        pass
    assert a.waited < 0.2 and c.waited >= 0.25 and T.time() - t0 >= 0.3


class _Proc:
    def __init__(self, rc=None):
        self.returncode = rc

    def poll(self):
        return self.returncode


def test_staged_readiness_names_the_failing_stage(monkeypatch):
    FB, b, _ = _bench({"stage_clock_wall_s": 0.2, "stage_joint_state_wall_s": 0.2,
                       "stage_models_wall_s": 0.2})
    monkeypatch.setattr(FB.rclpy, "ok", lambda: True)
    b.pool_combined = False
    b.now, b.js = (lambda: 0.0), {}
    stage, why, _ = FB._await_ready(b, [_Proc(), _Proc()])
    assert stage == "clock" and "no clock after" in why
    stage, why, _ = FB._await_ready(b, [_Proc(1), _Proc()])
    assert stage == "clock" and "gz server exited (code 1)" in why
    t = [1.0]
    b.now = lambda: t[0]
    stage, why, _ = FB._await_ready(b, [_Proc(), _Proc()])
    assert stage == "joint_state"
    b.js = {"gripper": (0.04, 0.0)}
    stage, why, _ = FB._await_ready(b, [_Proc(), _Proc()])
    assert stage == "clock" and "stuck" in why          # non-zero but not advancing

    def tick():
        t[0] += 0.05
        return t[0]
    b.now = tick
    b.jaw_selftest = lambda: "jaw did not open: x"
    stage, why, st = FB._await_ready(b, [_Proc(), _Proc()])
    assert stage == "selftest" and "jaw did not open" in why and "joint_state" in st
    b.jaw_selftest = lambda: None
    assert FB._await_ready(b, [_Proc(), _Proc()])[0] is None
    # the node still holds the LAST world's time: that is not the new clock
    b.now = lambda: 300.0
    stage, why, _ = FB._await_ready(b, [_Proc(), _Proc()], s_launch=300.0)
    assert stage == "clock" and "no clock after" in why


def test_report_timing_is_sim_robot_cycle_and_wall_only_as_throughput():
    from visual_servo_control import fruit_report as R
    rows = [dict(robot_cycle_s=str(5.0 + 0.1 * i), res_wall_s=str(10 + i), res_cpu_mhz="2265",
                 res_cpu_governor="schedutil") for i in range(20)]
    g = R.timing_summary(rows)
    assert g["robot_cycle_sim_med_s"] == pytest.approx(5.95) and g["n_robot_cycle"] == 20
    assert g["throughput_wall_med_s_per_trial"] == pytest.approx(19.5)
    txt = " ".join(R.timing_lines(g))
    assert "SIM time, the official timing" in txt and "budgeting only, not a result" in txt
    assert "schedutil" in txt and "2265" in txt


def test_mem_probe_reports_every_n_trials_without_tracing():
    import tracemalloc
    _, b, _ = _bench({"mem_probe_every": 2})
    logs = []

    class L:
        def info(self, m):
            logs.append(m)
    b.get_logger = lambda: L()
    for _ in range(4):
        b._mem_probe()
    assert len(logs) == 2 and "after 2 trials" in logs[0] and "malloc_trim" in logs[0]
    assert not tracemalloc.is_tracing()


def test_hanging_world_adds_the_jaw_to_a_renamed_scene_and_keeps_the_rest():
    pytest.importorskip("rclpy")
    from visual_servo_control import fruit_bench as FB
    scene = ('<?xml version="1.0"?><sdf version="1.8"><world name="ibvs_bench">'
             '<model name="tomato_plant_aoc"/></world></sdf>')
    jaw = FB.W.jaw_from_urdf(FB.xacro_urdf())
    sdf = FB.W.hanging_world_sdf(scene, jaw, (0.1, -0.2, 0.9, 1.5708))
    assert '<world name="%s"' % FB.W.WORLD in sdf and "ibvs_bench" not in sdf
    assert '<model name="tomato_plant_aoc"/>' in sdf
    assert sdf.count('<model name="%s">' % FB.W.JAW) == 1
    assert '<joint name="carriage_y"' in sdf and '<joint name="%s"' % FB.W.ROLL_JOINT in sdf
    assert sdf.index('<model name="%s">' % FB.W.JAW) < sdf.index("</world>")
    # the bench world is unchanged by sharing jaw_model_sdf
    assert FB.W.jaw_model_sdf(jaw) in FB.W.world_sdf(jaw, 0.1, 0.9, 0.8)


def test_hanging_rig_derives_the_stem_axis_from_the_scene_and_the_plant_model():
    pytest.importorskip("rclpy")
    import os
    from ament_index_python.packages import get_package_share_directory
    from visual_servo_control import fruit_bench as FB
    share = get_package_share_directory("ua_ibvs_sim")
    scene = open(os.path.join(share, "worlds", "greenhouse_harvest.world")).read()
    model = open(os.path.join(share, "models", "tomato_plant_aoc", "model.sdf")).read()
    x, y, z0, z1 = FB.plant_axis(scene, model, "tomato_plant_aoc")
    # the model's root joint pose plus its stem cylinder (pose z + length / 2)
    assert (x, y, z0) == pytest.approx((0.403, -0.031, 0.038))
    assert z1 == pytest.approx(0.038 + 0.98 + 0.98)
    synthetic = ('<sdf version="1.8"><model name="p"><joint name="w" type="fixed"><parent>world'
                 '</parent><child>b</child><pose>1 2 0.5 0 0 0</pose></joint><link name="b">'
                 '<collision name="c"><pose>0 0 1 0 0 0</pose><geometry><cylinder><radius>0.01'
                 '</radius><length>2</length></cylinder></geometry></collision></link></model></sdf>')
    inc = '<world><include><uri>model://p</uri><pose>0.1 0.2 0 0 0 0</pose></include></world>'
    assert FB.plant_axis(inc, synthetic, "p") == pytest.approx((1.1, 2.2, 0.5, 2.5))


def _hang_stub(strategy, support_min_d=0.0):
    _, b, _ = _bench({"hang_strategy": strategy})
    from visual_servo_control import fruit_bench as FB
    b.__class__ = FB.HangBench
    b.pad_w, b.effort_limit, b.support_min_d = 0.008, 10.0, support_min_d
    return b


def test_hanging_support_strategy_plans_the_support_grasp_where_the_planner_would_not():
    """smoke2 (v6 step H): the planner chose a side grasp for wet 72-92 g
    hanging fruit, which holds them but cannot pull them off by friction.
    hang_strategy support plans the support grasp under the SAME ceiling."""
    spec = M.sample_batch(M.load_table(), 42, 1, ["truss_tov"], ["red"], wet=True)[0]
    spec = M.FruitSpec(**dict(spec.as_dict(), mass_kg=0.08))
    side = _hang_stub("planner").hang_plan(spec, 1.0)
    sup = _hang_stub("support").hang_plan(spec, 1.0)
    assert side.strategy != "support"
    assert sup.strategy == "support" and sup.roll_deg == GF.GraspConfig().support_roll_deg
    assert sup.force_ceiling_n <= side.force_ceiling_n + 1e-12
    big = _hang_stub("support", support_min_d=1.0).hang_plan(spec, 1.0)
    assert big.strategy == "decline" and "support minimum" in big.reason


def test_hanging_arc_swings_about_the_pivot_and_the_trailing_pad_pushes():
    pytest.importorskip("rclpy")
    import math
    from visual_servo_control import fruit_bench as FB
    q0, pc = np.array([-0.2, 0.0, -1.0]), np.array([-0.2, 0.0, -0.94])   # fruit 60 mm below
    th0 = math.atan2(q0[2] - pc[2], q0[1] - pc[1])
    for phi in (0.0, math.pi / 2, math.radians(150)):
        tgt, tan = FB.arc_point(q0, pc, th0, phi)
        assert np.linalg.norm(tgt[1:] - pc[1:]) == pytest.approx(0.06)
        assert tgt[0] == q0[0] and abs(np.dot(tan, tgt - pc)) < 1e-12
    tgt, tan = FB.arc_point(q0, pc, th0, math.pi / 2)        # swung to +y, level
    assert tgt[1:] == pytest.approx([0.06, -0.94]) and tan == pytest.approx([0, 0, 1])
    jaw = {"fingers": [{"axis": (0, 1, 0)}, {"axis": (0, -1, 0)}]}
    # side grasp (roll 0), swinging towards +y: the finger on -y pushes
    assert FB.trailing_pad(jaw, 0.0, np.array([0.0, 1.0, 0.0])) == 1
    # rolled 90 deg with the swing, now moving up: the finger now below pushes
    assert FB.trailing_pad(jaw, math.pi / 2, np.array([0.0, 0.0, 1.0])) == 1
    assert FB.trailing_pad(jaw, 0.0, np.array([0.0, -1.0, 0.0])) == 0


def test_arc_squeeze_plus_push_never_exceeds_the_ceiling():
    """arc2 (v6 step H): squeeze at the ceiling plus the bending push bruised
    5 of 5 fruit by 0.1-2.6 %. The squeeze is capped instead; no limit moves."""
    pytest.importorskip("rclpy")
    from visual_servo_control import fruit_bench as FB
    cap = FB.arc_squeeze_cap(2.159, 0.3, 0.0938, 0.054)
    assert cap + 0.0938 / 0.054 == pytest.approx(2.159)
    assert FB.arc_squeeze_cap(1.3, 0.3, 0.0938, 0.054) is None      # push 1.74 N > 1.3 - 0.3
