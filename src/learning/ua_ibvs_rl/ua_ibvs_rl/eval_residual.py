#!/usr/bin/env python3
"""Run the ablation arms and the statistics, and write the CSV a table is
made from (Phase R4).

    python3 scripts/eval_residual.py --ckpt results/r2_seed0/ckpt_final.pt \\
        --episodes 200 --out results/r4_ablation

    # the alpha sweep that H13 is about
    python3 scripts/eval_residual.py --ckpt ... --alpha-sweep 0,0.25,0.5,0.75,1.0

    # robustness: the sigma_Z sweep H11 is about
    python3 scripts/eval_residual.py --ckpt ... --depth-sweep 0.002,0.01,0.02,0.03

Everything is PAIRED on episode seeds: for every seed, every arm sees the same
fruit, the same radius, the same noise draw and the same frame intervals. That
is what makes a signed-rank test over seeds legitimate, and it is why the
arms are run inside one process rather than as separate invocations.

The statistics are a paired bootstrap CI on the median difference and a
Wilcoxon signed-rank test, both implemented here in numpy. scipy is used if
it is importable and its p-value is printed ALONGSIDE the local one as a
cross-check -- not instead of it. A statistic nobody can re-run from the CSV
is not a result.
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ua_ibvs_rl import config as cfgmod          # noqa: E402

cfgmod.bootstrap_source_path()   # sibling workspace packages, source checkout
from ua_ibvs_rl import policy_io                 # noqa: E402
from ua_ibvs_rl.envs import AnalyticServoEnv     # noqa: E402


# --------------------------------------------------------------- statistics
def wilcoxon_signed_rank(d):
    """Two-sided p-value for the paired differences `d`, normal approximation
    with a tie correction. Zeros are dropped (Wilcoxon's own convention).

    Written out rather than imported so that the number in the paper can be
    recomputed from the CSV by anyone, on a machine with no scipy. For n < 10
    the normal approximation is poor and this function says so in its return
    value rather than quietly returning a p that means nothing.
    """
    d = np.asarray(d, float)
    d = d[d != 0.0]
    n = d.size
    if n == 0:
        return dict(p=float("nan"), n=0, note="all differences were zero")
    r = _rankdata(np.abs(d))
    w_plus = float(np.sum(r[d > 0]))
    w_minus = float(np.sum(r[d < 0]))
    w = min(w_plus, w_minus)
    mu = n * (n + 1) / 4.0
    _u, counts = np.unique(_rankdata(np.abs(d)), return_counts=True)
    tie = float(np.sum(counts ** 3 - counts))
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0)
    if sigma <= 0:
        return dict(p=float("nan"), n=n, note="zero variance")
    z = (w - mu) / sigma
    p = 2.0 * 0.5 * (1.0 + _erf(-abs(z) / np.sqrt(2.0)))
    note = "ok" if n >= 10 else ("n=%d < 10: the normal approximation is not "
                                 "reliable here" % n)
    return dict(p=float(p), n=n, z=float(z), w=w, note=note)


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, float)
    ranks[order] = np.arange(1, a.size + 1, dtype=float)
    # average ties
    i = 0
    s = a[order]
    while i < a.size:
        j = i
        while j + 1 < a.size and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = np.mean(ranks[order[i:j + 1]])
        i = j + 1
    return ranks


def _erf(x):
    return float(np.vectorize(_erf_scalar)(x))


def _erf_scalar(x):
    # Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 -- adequate for a p-value
    # quoted to three figures, and it introduces no dependency.
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return sign * y


def bootstrap_median_ci(d, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the median of paired differences."""
    rng = np.random.RandomState(seed)
    d = np.asarray(d, float)
    if d.size == 0:
        return (float("nan"), float("nan"))
    idx = rng.randint(0, d.size, size=(n_boot, d.size))
    meds = np.median(d[idx], axis=1)
    return (float(np.percentile(meds, 100 * alpha / 2.0)),
            float(np.percentile(meds, 100 * (1 - alpha / 2.0))))


# ------------------------------------------------------------------- arms
def run_arm(cfg, agent, seeds, alpha, overrides=None):
    """One arm over the given seeds. `agent=None` is the base-only arm."""
    rows = []
    for sd in seeds:
        c = cfgmod.deep_copy(cfg)
        for path, value in (overrides or {}).items():
            node = c
            keys = path.split(".")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
        env = AnalyticServoEnv(c, seed=int(sd))
        obs = env.reset()
        total = 0.0
        info = None
        clamps = 0
        while True:
            if agent is None:
                a = np.zeros(env.action_dim)
                st_alpha = 0.0
            else:
                a = agent.act(obs, deterministic=True)
                st_alpha = alpha
            obs, r, done, info = env.step(a, alpha=st_alpha)
            total += r
            if info["clamp"]["clamped_rate"] or info["clamp"]["clamped_limit"] \
                    or info["clamp"]["refused_collision"]:
                clamps += 1
            if done:
                break
        rows.append(dict(seed=int(sd), ret=total,
                         success=1.0 if info["succeeded"] else 0.0,
                         steps=float(info["steps"]),
                         gt_jaw_error_m=float(info["gt_jaw_error_m"]),
                         lost=1.0 if info["lost_frame"] else 0.0,
                         halted=1.0 if info["halted"] else 0.0,
                         clamped_frames=float(clamps),
                         a_norm=float(info["a_norm"])))
    return rows


def summarise(name, rows):
    g = lambda k: np.array([r[k] for r in rows], float)       # noqa: E731
    return dict(arm=name,
                n=len(rows),
                success=float(np.mean(g("success"))),
                median_return=float(np.median(g("ret"))),
                median_steps=float(np.median(g("steps"))),
                median_gt_err_m=float(np.median(g("gt_jaw_error_m"))),
                lost_rate=float(np.mean(g("lost"))),
                halt_rate=float(np.mean(g("halted"))),
                clamped_frames=float(np.median(g("clamped_frames"))),
                mean_a_norm=float(np.mean(g("a_norm"))))


def compare(base_rows, res_rows, label, fh=None):
    d_ret = np.array([b["ret"] - a["ret"]
                      for a, b in zip(base_rows, res_rows)], float)
    d_steps = np.array([b["steps"] - a["steps"]
                        for a, b in zip(base_rows, res_rows)], float)
    w = wilcoxon_signed_rank(d_ret)
    lo, hi = bootstrap_median_ci(d_ret)
    print("\n%s" % label)
    print("  base     " + _fmt(summarise("base", base_rows)))
    print("  residual " + _fmt(summarise("residual", res_rows)))
    print("  paired median return delta %+.3f  95%% CI [%+.3f, %+.3f]"
          % (np.median(d_ret), lo, hi))
    print("  Wilcoxon signed-rank p=%.4g (n=%d, %s)"
          % (w["p"], w["n"], w["note"]))
    print("  paired median step delta   %+.1f" % np.median(d_steps))
    try:
        from scipy.stats import wilcoxon as _sw
        print("  cross-check (scipy) p=%.4g" % _sw(d_ret).pvalue)
    except Exception:
        print("  cross-check (scipy) unavailable on this host")
    return dict(label=label, median_delta=float(np.median(d_ret)),
                ci_lo=lo, ci_hi=hi, p=w["p"], n=w["n"])


def _fmt(s):
    return ("succ %.3f  med return %8.2f  med steps %5.1f  med gt err "
            "%.4f m  lost %.3f  halt %.3f  |a| %.3f"
            % (s["success"], s["median_return"], s["median_steps"],
               s["median_gt_err_m"], s["lost_rate"], s["halt_rate"],
               s["mean_a_norm"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=2000000,
                    help="first evaluation seed; keep disjoint from training")
    ap.add_argument("--out", default="results/r4_ablation")
    ap.add_argument("--alpha-sweep", default=None,
                    help="comma-separated alphas, for H13")
    ap.add_argument("--depth-sweep", default=None,
                    help="comma-separated sigma_Z upper bounds, for H11")
    args = ap.parse_args()

    cfg, config_sha = cfgmod.load(args.config)
    git_sha = cfgmod.git_sha()
    payload = policy_io.load(args.ckpt)
    same = policy_io.check_config_match(payload, config_sha, log=print)
    agent = policy_io.build_agent(payload, cfg)

    seeds = [args.seed0 + k for k in range(args.episodes)]
    outdir = os.path.abspath(args.out)
    if not os.path.isdir(outdir):
        os.makedirs(outdir)

    fh = open(os.path.join(outdir, "ablation.csv"), "w")
    policy_io.write_result_header(
        fh, cfg, config_sha, git_sha,
        extra_lines=["checkpoint: %s" % os.path.abspath(args.ckpt),
                     "checkpoint_git_sha: %s" % payload.get("git_sha"),
                     "config_matches_checkpoint: %s" % same,
                     "episodes: %d (paired, seeds %d..%d)"
                     % (len(seeds), seeds[0], seeds[-1]),
                     "hardware: %r" % policy_io.hardware_state()])
    w = csv.writer(fh)
    w.writerow(["condition", "arm", "n", "success", "median_return",
                "median_steps", "median_gt_err_m", "lost_rate", "halt_rate",
                "clamped_frames", "mean_a_norm"])

    def emit(condition, name, rows):
        s = summarise(name, rows)
        w.writerow([condition, name, s["n"], "%.4f" % s["success"],
                    "%.4f" % s["median_return"], "%.2f" % s["median_steps"],
                    "%.5f" % s["median_gt_err_m"], "%.4f" % s["lost_rate"],
                    "%.4f" % s["halt_rate"], "%.2f" % s["clamped_frames"],
                    "%.4f" % s["mean_a_norm"]])
        fh.flush()

    alpha_deploy = float(cfg["residual"]["alpha_deploy"])
    base_rows = run_arm(cfg, None, seeds, 0.0)
    emit("nominal", "A0_base", base_rows)
    res_rows = run_arm(cfg, agent, seeds, alpha_deploy)
    emit("nominal", "A10_base_plus_residual", res_rows)
    compare(base_rows, res_rows, "H10  nominal conditions")

    if args.alpha_sweep:
        for a in [float(x) for x in args.alpha_sweep.split(",")]:
            rows = run_arm(cfg, agent, seeds, a)
            emit("alpha=%.3f" % a, "A10_base_plus_residual", rows)
            compare(base_rows, rows, "H13  alpha = %.3f" % a)

    if args.depth_sweep:
        for sz in [float(x) for x in args.depth_sweep.split(",")]:
            ov = {"randomise.depth_sigma_m": [sz, sz]}
            b = run_arm(cfg, None, seeds, 0.0, ov)
            r = run_arm(cfg, agent, seeds, alpha_deploy, ov)
            emit("sigma_Z=%.4f" % sz, "A0_base", b)
            emit("sigma_Z=%.4f" % sz, "A10_base_plus_residual", r)
            compare(b, r, "H11  sigma_Z = %.4f m" % sz)

    fh.close()
    print("\nwrote %s" % os.path.join(outdir, "ablation.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
