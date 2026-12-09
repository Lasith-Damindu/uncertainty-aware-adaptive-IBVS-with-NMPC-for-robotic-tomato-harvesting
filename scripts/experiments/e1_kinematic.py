#!/usr/bin/env python3
"""E1 kinematic rerun (C1'), readiness Phase 6. Run inside the container with
setup_env.sh sourced:

    python3 scripts/experiments/e1_kinematic.py <out_dir> [--n 50] [--sweep-n 20] [--jobs 3]

Part A: the 4 C1 laws + IBVS + R_hat (H1) + hybrid + feed-forward (H2), the 6
conditions, n paired trials per cell (common random numbers per trial seed).
Part B: the Table XII gain sweep (hybrid, damping 0.06, noise and drift,
step fraction 0.2/0.4/0.8 x lambda_inf 0.5/1.0/2.0), sweep-n paired trials.
EVALUATION SEEDS ONLY: trial i uses seed 2 000 000 + i (seeds 100-119 were
the tuning/smoke seeds). The model is the rebuilt C1 (kinematic_study.py,
validated against Table XI with documented deviations, E1/C1_reference.md).

Writes episodes.csv (one row per trial), summary.json (cells, paired tests,
H1/H2 criteria from report Table XVIII, unchanged) and figures/.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as ST  # noqa: E402

from visual_servo_control import kinematic_study as KS  # noqa: E402

#: evaluation seeds; E1_SEED0 overrides ONLY for a plumbing smoke test (tuning seeds)
SEED0 = int(os.environ.get("E1_SEED0", 2_000_000))
LAWS = KS.LAWS + KS.E1_ARMS
SWEEP_CONDS = ("noise", "drift 5 mm/s")
SWEEP_STEP = (0.2, 0.4, 0.8)
SWEEP_LAMINF = (0.5, 1.0, 2.0)
SWEEP_DAMPING = 0.06
FIELDS = ("part", "condition", "law", "trial", "seed", "step_frac", "lambda_inf", "damping",
          "converged", "t_conv_s", "lateral_mm", "axial_mm", "rise_s", "overshoot_pct",
          "settle_s", "ss_px", "cmd_sd_rad_s", "R_used_mm")


def _mm(x):
    return None if x is None else 1e3 * x


def _cell(job):
    part, cond, law, n, over = job
    prm = KS.live_params(**over)
    rows = KS.run_cell(cond, law, n=n, seed0=SEED0, prm=prm)
    out = []
    for i, r in enumerate(rows):
        out.append(dict(part=part, condition=cond, law=law, trial=i, seed=SEED0 + i,
                        step_frac=prm["step_frac"], lambda_inf=prm["lambda_inf"],
                        damping=prm["damping"], converged=bool(r["converged"]),
                        t_conv_s=r["t_conv"], lateral_mm=_mm(r["lateral"]),
                        axial_mm=_mm(r["axial"]), rise_s=r["rise"],
                        overshoot_pct=r["overshoot"], settle_s=r["settle"], ss_px=r["ss"],
                        cmd_sd_rad_s=r.get("cmd_sd"), R_used_mm=_mm(r.get("R_used"))))
    return out


def _col(rows, k):
    return np.array([np.nan if r[k] is None else float(r[k]) for r in rows], float)


def _cell_summary(rows):
    k = sum(r["converged"] for r in rows)
    rate, lo, hi = ST.wilson(k, len(rows))
    s = dict(n=len(rows), converged=k, conv_rate=rate, conv_ci95=[lo, hi])
    for f in ("lateral_mm", "axial_mm", "t_conv_s", "rise_s", "overshoot_pct", "settle_s",
              "ss_px", "cmd_sd_rad_s"):
        v = _col(rows, f)
        v = v[np.isfinite(v)]
        s[f] = (dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                     q75=float(np.percentile(v, 75))) if v.size else None)
    if s["t_conv_s"] is not None:   # Table XII: median time over CONVERGED trials
        v = _col([r for r in rows if r["converged"]], "t_conv_s")
        s["t_conv_s"] = dict(median=float(np.median(v))) if v.size else None
    return s


def _paired(a, b):
    """b vs a (same seeds): convergence McNemar, lateral/axial/cmd_sd Wilcoxon."""
    a = sorted(a, key=lambda r: r["seed"])
    b = sorted(b, key=lambda r: r["seed"])
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    out = dict(converged=ST.mcnemar_exact([r["converged"] for r in a],
                                          [r["converged"] for r in b]))
    for f in ("lateral_mm", "axial_mm", "cmd_sd_rad_s"):
        out[f] = ST.paired_continuous(_col(a, f), _col(b, f))
    return out


def criteria(cells, paired):
    """Report Table XVIII H1/H2 analytic criteria, as written (not tuned)."""
    def med(cond, law, f):
        c = cells.get("%s | %s" % (cond, law))
        return None if c is None or c[f] is None else c[f]["median"]
    h1 = []
    for cond, lim in (("small fruit", 9.0), ("large fruit", 11.0)):
        m = med(cond, "closed, ibvs + R_hat", "axial_mm")
        h1.append(dict(criterion="IBVS + R_hat axial error <= %.0f mm (%s)" % (lim, cond),
                       measured_mm=m, pass_=None if m is None else bool(m <= lim)))
    d = "drift 5 mm/s"
    ff, p = "closed, hybrid + feed-forward", "closed, hybrid"
    lat = med(d, ff, "lateral_mm")
    c = cells.get("%s | %s" % (d, ff))
    sd_ff, sd_p = med(d, ff, "cmd_sd_rad_s"), med(d, p, "cmd_sd_rad_s")
    ratio = None if not sd_ff or not sd_p else sd_ff / sd_p
    h2 = [dict(criterion="lateral error <= 1.5 mm (5 mm/s drift, lambda_inf 1)",
               measured_mm=lat, pass_=None if lat is None else bool(lat <= 1.5)),
          dict(criterion="convergence >= 95 %", measured=c["conv_rate"] if c else None,
               ci95=c["conv_ci95"] if c else None,
               pass_=None if c is None else bool(c["conv_rate"] >= 0.95)),
          dict(criterion="command SD <= 1.2 x the proportional law's "
                         "(median per-trial SD norm, feed-forward / proportional)",
               measured_ratio=ratio, pass_=None if ratio is None else bool(ratio <= 1.2),
               paired=paired.get("%s | %s vs %s" % (d, ff, p), {}).get("cmd_sd_rad_s"))]
    return dict(H1=h1, H2=h2)


def figures(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    A = [r for r in rows if r["part"] == "A"]
    conds = list(KS.CONDITIONS)
    for f, label in (("lateral_mm", "lateral landing error (mm)"),
                     ("axial_mm", "axial landing error (mm)")):
        fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), sharey=False)
        for ax, cond in zip(axs.ravel(), conds):
            data = [_col([r for r in A if r["condition"] == cond and r["law"] == law], f)
                    for law in LAWS]
            ax.boxplot([d[np.isfinite(d)] for d in data], showfliers=False)
            ax.set_xticks(range(1, len(LAWS) + 1))
            ax.set_xticklabels([l.replace("closed, ", "C ").replace("open, ", "O ")
                                .replace("feed-forward", "FF") for l in LAWS],
                               rotation=40, ha="right", fontsize=7)
            ax.set_title(cond, fontsize=9)
            ax.set_ylabel(label, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figures", "E1_%s.png" % f), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--sweep-n", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    # the code revision at START (editing during a run must not relabel it)
    rev = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse",
                          "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "status",
                            "--porcelain", "--", ":/src/control", ":/scripts/experiments"],
                           capture_output=True, text=True).stdout.strip() != ""
    os.makedirs(a.out, exist_ok=True)
    jobs = [("A", c, l, a.n, {}) for c in KS.CONDITIONS for l in LAWS]
    jobs += [("B", c, "closed, hybrid", a.sweep_n,
              dict(step_frac=sf, lambda_inf=li, damping=SWEEP_DAMPING))
             for c in SWEEP_CONDS for sf in SWEEP_STEP for li in SWEEP_LAMINF]
    with Pool(a.jobs) as pool:
        rows = [r for cell in pool.map(_cell, jobs, chunksize=1) for r in cell]
    with open(os.path.join(a.out, "episodes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    cells, sweep, paired = {}, {}, {}
    for r in rows:
        key = "%s | %s" % (r["condition"], r["law"])
        if r["part"] == "A":
            cells.setdefault(key, []).append(r)
        else:
            sweep.setdefault("%s | step %.1f | lambda_inf %.1f"
                             % (r["condition"], r["step_frac"], r["lambda_inf"]), []).append(r)
    for c in KS.CONDITIONS:
        for base, arm in (("closed, ibvs", "closed, ibvs + R_hat"),
                          ("closed, hybrid", "closed, hybrid + feed-forward")):
            paired["%s | %s vs %s" % (c, arm, base)] = _paired(
                cells["%s | %s" % (c, base)], cells["%s | %s" % (c, arm)])
    cell_s = {k: _cell_summary(v) for k, v in cells.items()}
    summary = dict(study="E1 kinematic rerun (C1')", code_rev=rev, dirty=dirty,
                   seeds="%d..%d" % (SEED0, SEED0 + max(a.n, a.sweep_n) - 1),
                   n=a.n, sweep_n=a.sweep_n, choices=KS.CHOICES, live=KS.live_params(),
                   cells=cell_s, paired=paired,
                   sweep={k: _cell_summary(v) for k, v in sweep.items()},
                   criteria=criteria(cell_s, paired),
                   model_caveat="rebuilt C1 (E1/C1_reference.md): drift convergence fractions "
                                "and look-then-move drift error deviate from Table XI")
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    figures(rows, a.out)
    print(json.dumps(summary["criteria"], indent=1, default=float))


if __name__ == "__main__":
    main()
