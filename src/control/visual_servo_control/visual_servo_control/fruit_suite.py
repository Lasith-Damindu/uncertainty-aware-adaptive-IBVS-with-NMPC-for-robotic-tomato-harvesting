#!/usr/bin/env python3
"""The fruit-layer test suite in ONE headless command, from ONE seed.

    ros2 run visual_servo_control fruit_suite --seed 42
        [--n 5] [--shards 3] [--model ripeness_model.json] [--out DIR]
        [--skip-tests] [--skip-baseline] [--max-trials K]
        [--bench-param KEY:=VALUE ...] [--fit-args "..."] [--train-shards S]

Steps, each logged under <out>/:
  1. unit tests  pytest on fruit_model, grasp_force, fruit_perception
  2. training    (only without --model) fruit_bench mode:=train on the
                 TRAINING seed, then fruit_perception_fit on its frames
  3. baseline    fruit_bench grasp_perceived, grasp_policy:=legacy (the
                 pre-fruit-layer fixed squeeze), same fruit as step 4
  4. aware       fruit_bench grasp_perceived, grasp_policy:=aware + model
  5. report      report.md / report.html / summary.json / heatmaps
Sweep: variety (cherry, truss_tov, beefsteak) x ripeness (6) x dry/wet x
lighting (3) x acceleration (slow/normal/fast) x n fruit.

SHARDS RUN IN PARALLEL, ISOLATED: each gets its own IGN_PARTITION and
ROS_DOMAIN_ID, so their gz servers and bridges never see each other. Two
servers on one world name in one partition silently break /clock (the development notes).
The suite REFUSES to start if another gz server is running rather than
killing it: it may be someone's live session.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from visual_servo_control import fruit_report as R

SRC = Path(__file__).resolve().parents[3]          # .../src (symlink install)
TESTS = ["sim/ua_ibvs_sim/test/test_fruit_model.py",
         "control/visual_servo_control/test/test_grasp_force.py",
         "perception/ua_ibvs_perception/test/test_fruit_perception.py"]


def share(pkg):
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory(pkg)


def log(msg):
    print("[fruit_suite %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


EXTRA = []        # --bench-param, passed to EVERY bench run (train, baseline, aware)
STAGGER_S = 5.0   # --stagger-s, wall seconds between shard launches
DOMAIN_BASE = 60  # --domain-base, ROS_DOMAIN_ID of shard 0 (two suites at once need apart)


def bench_cmd(out, params):
    cfg = os.path.join(share("visual_servo_control"), "config")
    cmd = ["ros2", "run", "visual_servo_control", "fruit_bench", "--ros-args",
           "--params-file", os.path.join(cfg, "fruit_bench.yaml"),
           "--params-file", os.path.join(cfg, "grasp_force.yaml"),
           "-p", "fruit_bench.out_dir:=%s" % out]
    for k, v in params.items():
        cmd += ["-p", "fruit_bench.%s:=%s" % (k, v)]
    for kv in EXTRA:
        # grasp_force.* keys pass through as given; anything else is a bench key
        cmd += ["-p", kv if kv.startswith("grasp_force.") else "fruit_bench." + kv]
    return cmd


def run_sharded(label, root, params, shards):
    """Run one sweep as `shards` parallel bench processes; merge their CSVs."""
    procs = []
    for i in range(shards):
        out = os.path.join(root, "%s_shard%d" % (label, i))
        part = "fruitsuite_%d_%s_%d" % (os.getpid(), label, i)
        # Fortress reads IGN_PARTITION; GZ_PARTITION is its Garden+ name
        env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN_BASE + i), IGN_PARTITION=part, GZ_PARTITION=part)
        if i and STAGGER_S > 0:
            time.sleep(STAGGER_S)       # v6 step C: shard launches apart
        p = dict(params, shard_index=i, shard_count=shards)
        lf = open(out + ".log", "w")
        procs.append((out, subprocess.Popen(bench_cmd(out, p), env=env, stdout=lf,
                                            stderr=subprocess.STDOUT)))
        log("%s shard %d started (domain %s, partition %s)" % (label, i, env["ROS_DOMAIN_ID"],
                                                               env["IGN_PARTITION"]))
    rcs = [pr.wait() for _, pr in procs]
    if any(rcs):
        log("WARNING %s: shard exit codes %s; see %s/*.log" % (label, rcs, root))
    rows, fields = [], None
    for out, _ in procs:
        path = os.path.join(out, "trials.csv")
        if not os.path.exists(path):
            log("WARNING %s: %s missing" % (label, path))
            continue
        with open(path) as fh:
            rd = csv.DictReader(fh)
            fields = rd.fieldnames
            for r in rd:
                r["run_dir"] = out
                rows.append(r)
    rows.sort(key=lambda r: int(r["trial"]))
    merged = os.path.join(root, "%s_trials.csv" % label)
    with open(merged, "w", newline="") as fh:
        w = csv.DictWriter(fh, (fields or []) + ["run_dir"])
        w.writeheader()
        w.writerows(rows)
    log("%s: %d trials merged -> %s" % (label, len(rows), merged))
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-trials", type=int, default=0)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--cultivars", nargs="+", default=["cherry", "truss_tov", "beefsteak"])
    ap.add_argument("--bench-param", action="append", default=[],
                    help="KEY:=VALUE for every bench run, e.g. support_grasp:=true, "
                         "pad_material:=silicone_dragon_skin_30, grasp_force.neighbour_softer:=false")
    ap.add_argument("--fit-args", default="",
                    help="extra arguments for fruit_perception_fit, e.g. '--wb leaf patch "
                         "--kind qda ordinal --decision map median --patch-albedo 0.5 0.5 0.5'")
    ap.add_argument("--train-shards", type=int, default=1)
    ap.add_argument("--stagger-s", type=float, default=5.0,
                    help="wall seconds between shard launches (0 = all at once, v5)")
    ap.add_argument("--domain-base", type=int, default=60,
                    help="ROS_DOMAIN_ID of shard 0; give concurrent suites ranges apart")
    ap.add_argument("--allow-running-gz", action="store_true",
                    help="start although other gz servers run (shards are partition-"
                         "isolated; use only for servers you started yourself)")
    a = ap.parse_args()
    EXTRA[:] = a.bench_param
    global STAGGER_S, DOMAIN_BASE
    STAGGER_S, DOMAIN_BASE = a.stagger_s, a.domain_base
    root = a.out or os.path.expanduser("~/potato_arm_runs/fruit_suite_%s"
                                       % time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(root, exist_ok=True)
    stale = subprocess.run(["pgrep", "-f", "ign gazebo"], capture_output=True, text=True).stdout
    if stale.strip() and a.allow_running_gz:
        log("WARNING: gz server(s) %s already running; starting anyway (--allow-running-gz)"
            % stale.split())
    elif stale.strip():
        log("REFUSING: gz server(s) already running (pids %s). Stop them (scripts/ws_kill.sh) "
            "and rerun; this suite will not kill a session it did not start."
            % stale.split())
        return 2
    json.dump(vars(a), open(os.path.join(root, "suite_args.json"), "w"), indent=1)

    if not a.skip_tests:
        log("unit tests")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--noconftest",
                            "-p", "no:cacheprovider"] + [str(SRC / t) for t in TESTS],
                           capture_output=True, text=True)
        open(os.path.join(root, "unit_tests.log"), "w").write(r.stdout + r.stderr)
        log("unit tests: %s" % (r.stdout.strip().splitlines() or ["?"])[-1])
        if r.returncode:
            log("unit tests FAILED; stopping (see unit_tests.log)")
            return 1

    model = a.model
    if not model:
        log("training ripeness classifier on the training seed")
        tdir = os.path.join(root, "train")
        if a.train_shards > 1:
            merged = run_sharded("train", root, dict(mode="train", seed=a.seed), a.train_shards)
            os.makedirs(os.path.join(tdir, "train_frames"), exist_ok=True)
            with open(merged) as fh, open(os.path.join(tdir, "trials.csv"), "w", newline="") as fo:
                rd = csv.DictReader(fh)
                wr = csv.DictWriter(fo, rd.fieldnames)
                wr.writeheader()
                for r in rd:
                    wr.writerow(r)
                    src = os.path.join(r["run_dir"], "train_frames", "%05d.npz" % int(r["trial"]))
                    dst = os.path.join(tdir, "train_frames", os.path.basename(src))
                    if os.path.exists(src) and not os.path.exists(dst):
                        os.symlink(src, dst)
        else:
            subprocess.run(bench_cmd(tdir, dict(mode="train", seed=a.seed)),
                           stdout=open(tdir + ".log", "w"), stderr=subprocess.STDOUT, check=True)
        import yaml
        leaf = yaml.safe_load(open(os.path.join(
            share("tomato_plantation_description"), "config",
            "tomato_biophysics.yaml")))["leaf"]["rgb"]
        subprocess.run([sys.executable, "-m", "ua_ibvs_perception.fruit_perception_fit", tdir,
                        "--leaf-rgb"] + [str(v) for v in leaf] + a.fit_args.split(),
                       stdout=open(tdir + "_fit.log", "w"), stderr=subprocess.STDOUT, check=True)
        model = os.path.join(tdir, "ripeness_model.json")
    log("ripeness model: %s" % model)

    common = dict(mode="grasp_perceived", seed=a.seed, n_per_cell=a.n,
                  cultivars="[%s]" % ", ".join(a.cultivars), max_trials=a.max_trials)
    runs = {}
    if not a.skip_baseline:
        runs["baseline"] = run_sharded("baseline", root, dict(common, grasp_policy="legacy"),
                                       a.shards)
    runs["aware"] = run_sharded("aware", root, dict(common, grasp_policy="aware",
                                                    model_path=model), a.shards)
    summ = R.full_report(root, runs)
    for label, s in summ.items():
        log("%s goals: %s" % (label, {k: (None if v["value"] is None else round(v["value"], 4),
                                          v["met"]) for k, v in s["goals"].items()}))
    log("report: %s" % os.path.join(root, "report.html"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
