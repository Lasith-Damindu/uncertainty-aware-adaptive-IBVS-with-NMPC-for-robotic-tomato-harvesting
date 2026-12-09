#!/usr/bin/env python3
"""Summaries of fruit_bench trials.csv (perception now; grasp sweep in Phase 5).

    python3 -m visual_servo_control.fruit_report <run_dir> [--json]
"""
import os
import functools
import csv
import json
import sys
from collections import defaultdict

import numpy as np

STAGES = ("green", "breaker", "turning", "pink", "light_red", "red")


def load(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def wilson(k, n, z=1.959964):
    """95 % Wilson score interval for k successes in n trials (Wilson 1927).
    (lo, hi), or (None, None) for n = 0."""
    if not n:
        return (None, None)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(max(0.0, c - h)), 4), round(float(min(1.0, c + h)), 4))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@functools.lru_cache(maxsize=None)
def _grasp_cfg(run_dir):
    """The grasp_force config a shard actually ran with (its meta.json)."""
    try:
        return json.load(open(os.path.join(run_dir, "meta.json")))["grasp_force"]
    except (OSError, TypeError, KeyError, ValueError):
        return {}


def perception_summary(rows):
    """Size error and ripeness accuracy, overall and per lighting/cultivar."""
    seen = [r for r in rows if r.get("d_true_eq_mm") not in ("", None)]
    ok = [r for r in seen if _f(r.get("size_err_pct")) is not None]
    out = dict(n_frames=len(seen), n_failed=len(seen) - len(ok))

    def size_stats(rs):
        e = np.array([abs(_f(r["size_err_pct"])) for r in rs])
        if not len(e):
            return {}
        return dict(n=len(e), mean_abs_pct=round(float(e.mean()), 3),
                    median_abs_pct=round(float(np.median(e)), 3),
                    p95_abs_pct=round(float(np.percentile(e, 95)), 3),
                    max_abs_pct=round(float(e.max()), 3),
                    within_10pct=round(float((e <= 10.0).mean()), 4),
                    within_10pct_ci95=wilson(int((e <= 10.0).sum()), len(e)))
    out["size"] = size_stats(ok)
    out["size_by_lighting"] = {L: size_stats([r for r in ok if r["lighting"] == L])
                               for L in sorted({r["lighting"] for r in ok})}
    out["size_by_cultivar"] = {c: size_stats([r for r in ok if r["cultivar"] == c])
                               for c in sorted({r["cultivar"] for r in ok})}
    cls = [r for r in ok if r.get("stage_pred")]
    if cls:
        acc = lambda rs: round(float(np.mean([r["stage"] == r["stage_pred"] for r in rs])), 4) \
            if rs else None  # noqa: E731
        out["ripeness_accuracy"] = acc(cls)
        out["ripeness_accuracy_ci95"] = wilson(sum(r["stage"] == r["stage_pred"] for r in cls),
                                               len(cls))
        out["ripeness_by_lighting"] = {L: acc([r for r in cls if r["lighting"] == L])
                                       for L in sorted({r["lighting"] for r in cls})}
        out["ripeness_within_one_stage"] = round(float(np.mean(
            [abs(STAGES.index(r["stage"]) - STAGES.index(r["stage_pred"])) <= 1 for r in cls])), 4)
        cm = defaultdict(lambda: defaultdict(int))
        for r in cls:
            cm[r["stage"]][r["stage_pred"]] += 1
        out["confusion"] = {t: {p: cm[t][p] for p in STAGES} for t in STAGES}
        conf = np.array([_f(r["stage_conf"]) for r in cls])
        right = np.array([r["stage"] == r["stage_pred"] for r in cls])
        out["confidence"] = dict(mean_when_right=round(float(conf[right].mean()), 3)
                                 if right.any() else None,
                                 mean_when_wrong=round(float(conf[~right].mean()), 3)
                                 if (~right).any() else None)
        # SAFETY CHECK of the planner's stage choice: a fruit planned as FIRMER
        # than it is gets a ceiling above its true bruise limit.
        firm = [r for r in cls if r.get("stage_probs")]
        if firm:
            def planned(r):
                if r.get("planned_stage"):          # v4: the bench records it
                    return r["planned_stage"]
                g = _grasp_cfg(r.get("run_dir"))
                cov, cmin = g.get("plausible_coverage", 0.99), g.get("min_confidence", 0.7)
                pr = sorted(((kv.split("=")[0], float(kv.split("=")[1]))
                             for kv in r["stage_probs"].split()), key=lambda kv: -kv[1])
                if _f(r["stage_conf"]) >= cmin:
                    return r["stage_pred"]
                st, c = [], 0.0
                for s_, p_ in pr:
                    st.append(s_)
                    c += p_
                    if c >= cov:
                        break
                return max(st, key=STAGES.index)
            firmer = sum(STAGES.index(planned(r)) < STAGES.index(r["stage"]) for r in firm)
            out["planned_stage_not_firmer_than_truth"] = round(1.0 - firmer / len(firm), 4)
            out["planned_firmer_than_truth_rate"] = round(firmer / len(firm), 4)
            out["planned_firmer_than_truth_ci95"] = wilson(firmer, len(firm))
    return out


def format_perception(s):
    lines = ["frames %d (failed %d)" % (s["n_frames"], s["n_failed"]),
             "size |error| %%: %s" % s["size"]]
    for k, v in s["size_by_lighting"].items():
        lines.append("  %-9s %s" % (k, v))
    if "ripeness_accuracy" in s:
        lines.append("ripeness accuracy %.3f (within one stage %.3f); by lighting %s"
                     % (s["ripeness_accuracy"], s["ripeness_within_one_stage"],
                        s["ripeness_by_lighting"]))
        lines.append("confidence %s" % s["confidence"])
        lines.append("confusion (rows true, cols predicted %s):" % (STAGES,))
        for t in STAGES:
            lines.append("  %-9s %s" % (t, [s["confusion"][t][p] for p in STAGES]))
    return "\n".join(lines)


#: The user's acceptance goals (fruit-layer brief).
GOALS = dict(bruise_crush_rate=("<=", 0.02), slip_drop_rate=("<=", 0.03),
             grasp_success=(">=", 0.95), size_within_10pct=(">=", 1.0),
             ripeness_accuracy=(">=", 0.90))
SEVERITY = (("crushed", 5), ("bruised", 4), ("dropped", 3), ("slipped", 2))


def _b(v):
    return str(v).strip().lower() == "true"


NOT_ATTEMPTED = ("DECLINED", "PERCEPTION_FAILED", "BENCH_FAULT", "SPAWN_FAILED")


def raw_rows(rows):
    """Rows as FIRST run: a retried trial (v5 step 2.5) gets its faulted
    first outcome back (a failure, not attempted)."""
    out = []
    for r in rows:
        if _b(r.get("retried")):
            r = dict(r, final_state=r.get("raw_final_state") or "BENCH_FAULT",
                     failure_reason=r.get("raw_failure_reason") or "", success="False",
                     bruised="False", crushed="False", slipped="False", dropped="False")
        out.append(r)
    return out


def grasp_summary(rows, _raw=True):
    """Grasp metrics over IN-SCOPE trials. Definitions, stated in the report:
    grasp_success   successes / in-scope trials (a DECLINE counts as a failure:
                    the fruit was not picked);
    bruise_crush    bruised-or-crushed / attempted (not declined) trials;
    slip_drop       slipped-or-dropped / attempted trials."""
    ins = [r for r in rows if _b(r.get("in_scope")) and r.get("final_state") != "OUT_OF_SCOPE"]
    # not grasp attempts: still FAILURES in grasp_success, excluded from the
    # per-attempt damage and slip rates
    att = [r for r in ins if r.get("final_state") not in NOT_ATTEMPTED]
    n, na = len(ins), len(att)
    rate = lambda k, rs, d: (sum(k(r) for r in rs) / d) if d else None  # noqa: E731
    cnt = lambda k, rs: sum(bool(k(r)) for r in rs)  # noqa: E731
    bench = lambda r: (r.get("final_state") in ("BENCH_FAULT", "SPAWN_FAILED")  # noqa: E731
                       or "BENCH FAULT" in (r.get("failure_reason") or ""))
    succ = lambda r: _b(r["success"])  # noqa: E731
    dmg = lambda r: _b(r["bruised"]) or _b(r["crushed"])  # noqa: E731
    slp = lambda r: _b(r["slipped"]) or _b(r["dropped"])  # noqa: E731
    clean = [r for r in ins if not bench(r)]
    out = dict(n_total=len(rows), n_out_of_scope=sum(r.get("final_state") == "OUT_OF_SCOPE"
                                                     for r in rows),
               n_in_scope=n, n_attempted=na,
               n_declined=sum(r.get("final_state") == "DECLINED" for r in ins),
               grasp_success=rate(lambda r: _b(r["success"]), ins, n),
               success_when_attempted=rate(lambda r: _b(r["success"]), att, na),
               bruise_crush_rate=rate(lambda r: _b(r["bruised"]) or _b(r["crushed"]), att, na),
               crush_rate=rate(lambda r: _b(r["crushed"]), att, na),
               slip_drop_rate=rate(lambda r: _b(r["slipped"]) or _b(r["dropped"]), att, na),
               drop_rate=rate(lambda r: _b(r["dropped"]), att, na),
               n_perception_failed=sum(r.get("final_state") == "PERCEPTION_FAILED" for r in ins),
               n_bench_fault=cnt(bench, ins),
               # headline grasp_success COUNTS bench faults as failures; these
               # two lines report them separately (user rule, v4)
               bench_fault_rate=rate(bench, ins, n),
               success_excl_bench_faults=rate(succ, clean, len(clean)),
               grasp_success_ci95=wilson(cnt(succ, ins), n),
               bruise_crush_ci95=wilson(cnt(dmg, att), na),
               slip_drop_ci95=wilson(cnt(slp, att), na),
               n_strategy={k: sum(r.get("strategy") == k for r in att)
                           for k in sorted({r.get("strategy") or "-" for r in att})},
               n_ghosts_removed=sum(int(_f(r.get("bench_ghosts_removed")) or 0) for r in rows),
               n_spawn_retries=sum(int(_f(r.get("bench_spawn_retries")) or 0) for r in rows))
    ct = [_f(r.get("cycle_time_s")) for r in att if _f(r.get("cycle_time_s"))]
    out["cycle_time_mean_s"] = round(float(np.mean(ct)), 2) if ct else None
    out.update(timing_summary(att))
    pp = [_f(r.get("peak_pressure_kPa")) for r in att if _f(r.get("peak_pressure_kPa"))]
    out["peak_pressure_p95_kPa"] = round(float(np.percentile(pp, 95)), 1) if pp else None
    if _raw:
        g = grasp_summary(raw_rows(rows), _raw=False)
        out.update(n_retried=sum(_b(r.get("retried")) for r in ins),
                   raw_grasp_success=g["grasp_success"], raw_grasp_success_ci95=g["grasp_success_ci95"],
                   raw_n_bench_fault=g["n_bench_fault"], raw_bench_fault_rate=g["bench_fault_rate"])
    return out


def goal_check(g, p):
    vals = dict(bruise_crush_rate=g.get("bruise_crush_rate"), slip_drop_rate=g.get("slip_drop_rate"),
                grasp_success=g.get("grasp_success"),
                size_within_10pct=(p.get("size") or {}).get("within_10pct"),
                ripeness_accuracy=p.get("ripeness_accuracy"))
    res = {}
    for k, (op, thr) in GOALS.items():
        v = vals[k]
        ci = dict(bruise_crush_rate=g.get("bruise_crush_ci95"),
                  slip_drop_rate=g.get("slip_drop_ci95"),
                  grasp_success=g.get("grasp_success_ci95"),
                  size_within_10pct=(p.get("size") or {}).get("within_10pct_ci95"),
                  ripeness_accuracy=p.get("ripeness_accuracy_ci95")).get(k)
        res[k] = dict(value=v, goal="%s %s" % (op, thr), ci95=ci,
                      met=None if v is None else (v <= thr if op == "<=" else v >= thr))
    return res


def failure_matrix(rows, a="cultivar", b="stage", order_b=STAGES):
    ins = [r for r in rows if _b(r.get("in_scope")) and r.get("final_state") != "OUT_OF_SCOPE"]
    A = sorted({r[a] for r in rows})
    M = np.full((len(A), len(order_b)), np.nan)
    N = np.zeros_like(M)
    for i, x in enumerate(A):
        for j, y in enumerate(order_b):
            rs = [r for r in ins if r[a] == x and r[b] == y]
            if rs:
                M[i, j] = 1.0 - np.mean([_b(r["success"]) for r in rs])
                N[i, j] = len(rs)
    return A, list(order_b), M, N


def worst_cases(rows, k=10):
    def score(r):
        s = max([v for key, v in SEVERITY if _b(r.get(key))] + [0])
        if not s and r.get("final_state") == "DECLINED":
            s = 1
        if not s and str(r.get("success")).lower() == "false":
            s = 1
        return (s, _f(r.get("peak_pressure_kPa")) or 0.0)
    bad = [r for r in rows if score(r)[0] > 0]
    return sorted(bad, key=score, reverse=True)[:k]


def _heatmap(path, title, A, B, M, N):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 0.8 + 0.6 * len(A)))
    im = ax.imshow(np.nan_to_num(M, nan=-0.05), vmin=0, vmax=1, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(B)), B, rotation=30)
    ax.set_yticks(range(len(A)), A)
    for i in range(len(A)):
        for j in range(len(B)):
            ax.text(j, i, "-" if np.isnan(M[i, j]) else "%.0f%%\nn=%d" % (100 * M[i, j], N[i, j]),
                    ha="center", va="center", fontsize=7)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="failure rate")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def timing_summary(rows):
    """v6 step G. The ROBOT CYCLE is SIM time (robot_cycle_s: what a robot
    would spend; bench-only spawn/park/settle excluded) and is the official
    timing result. Wall time is THROUGHPUT only (median per trial over many
    trials), reported beside the CPU governor and frequency it ran at, and
    never as a result: this machine's clocks are not pinned (the development notes)."""
    rc = [_f(r.get("robot_cycle_s")) for r in rows if _f(r.get("robot_cycle_s"))]
    wall = [_f(r.get("res_wall_s")) for r in rows if _f(r.get("res_wall_s"))]
    mhz = [_f(r.get("res_cpu_mhz")) for r in rows if _f(r.get("res_cpu_mhz"))]
    gov = sorted({r.get("res_cpu_governor") for r in rows if r.get("res_cpu_governor")})
    return dict(
        robot_cycle_sim_med_s=round(float(np.median(rc)), 2) if rc else None,
        robot_cycle_sim_p95_s=round(float(np.percentile(rc, 95)), 2) if rc else None,
        n_robot_cycle=len(rc),
        throughput_wall_med_s_per_trial=round(float(np.median(wall)), 2) if wall else None,
        n_wall=len(wall),
        cpu_mhz_med=round(float(np.median(mhz))) if mhz else None,
        cpu_mhz_range=[round(min(mhz)), round(max(mhz))] if mhz else None,
        cpu_governor=gov)


def timing_lines(g):
    if g.get("robot_cycle_sim_med_s") is None:
        return []
    out = ["", "Robot cycle (SIM time, the official timing): median %.2f s, p95 %.2f s over %d "
           "attempted trials." % (g["robot_cycle_sim_med_s"], g["robot_cycle_sim_p95_s"],
                                  g["n_robot_cycle"])]
    if g.get("throughput_wall_med_s_per_trial") is not None:
        out.append("Throughput (WALL, budgeting only, not a result): median %.2f s per trial "
                   "per simulator over %d trials; CPU governor %s, %s MHz (median %s). Clocks "
                   "not pinned (jetson_clocks/nvpmodel need sudo on the host)." % (
                       g["throughput_wall_med_s_per_trial"], g["n_wall"],
                       "/".join(g["cpu_governor"]) or "unknown",
                       "-".join(map(str, g["cpu_mhz_range"] or [])) or "unknown",
                       g["cpu_mhz_med"]))
    return out


def full_report(out_dir, runs):
    """runs: {label: merged trials.csv path}. Writes report.md, report.html,
    summary.json and heatmap PNGs into out_dir; returns the summary."""
    import html
    import os
    summ = {}
    md = ["# Fruit-layer test suite report", ""]
    for label, path in runs.items():
        rows = load(path)
        g, p = grasp_summary(rows), perception_summary(rows)
        summ[label] = dict(grasp=g, perception=p, goals=goal_check(g, p))
        A, B, M, N = failure_matrix(rows)
        _heatmap(os.path.join(out_dir, "heatmap_%s.png" % label),
                 "%s: failure rate, variety x ripeness (in-scope)" % label, A, B, M, N)
        summ[label]["breakdown"] = {
            key: {v: grasp_summary([r for r in rows if r.get(key) == v])
                  for v in sorted({r.get(key, "") for r in rows})}
            for key in ("cultivar", "wet", "lighting", "accel_level")}
        md += ["## %s" % label, "", "Trials: %s" % path, "",
               "| goal | value | 95% CI (Wilson) | target | met |", "|---|---|---|---|---|"]
        for k, v in summ[label]["goals"].items():
            ci = v.get("ci95") or (None, None)
            md.append("| %s | %s | %s | %s | %s |" % (k, "-" if v["value"] is None else
                      "%.4f" % v["value"], "-" if ci[0] is None else "%.4f - %.4f" % tuple(ci),
                      v["goal"], {None: "n/a", True: "yes", False: "NO"}[v["met"]]))
        md += ["", "Bench faults (counted as failures above): %d of %d in-scope (%.2f %%); "
               "success excluding them: %s" % (
                   g["n_bench_fault"], g["n_in_scope"], 100 * (g["bench_fault_rate"] or 0),
                   "-" if g["success_excl_bench_faults"] is None
                   else "%.4f" % g["success_excl_bench_faults"])]
        if g.get("n_retried"):
            md += ["", "Infrastructure faults retried once with the same seed: %d. RAW (first "
                   "outcome) grasp_success %.4f (CI %s), bench faults %d (%.2f %%); the "
                   "table above uses the retried outcome." % (
                       g["n_retried"], g["raw_grasp_success"] or 0,
                       g["raw_grasp_success_ci95"], g["raw_n_bench_fault"],
                       100 * (g["raw_bench_fault_rate"] or 0))]
        md += timing_lines(g)
        md += ["", "Grasp: `%s`" % json.dumps(g), "",
               "![heatmap](heatmap_%s.png)" % label, "",
               "| by | value | in-scope | success | bruise/crush | slip/drop | declined |",
               "|---|---|---|---|---|---|---|"]
        fmt = lambda v: "-" if v is None else "%.3f" % v  # noqa: E731
        for key, d in summ[label]["breakdown"].items():
            for v, s in d.items():
                if s["n_in_scope"]:
                    md.append("| %s | %s | %d | %s | %s | %s | %d |" % (
                        key, v, s["n_in_scope"], fmt(s["grasp_success"]),
                        fmt(s["bruise_crush_rate"]), fmt(s["slip_drop_rate"]), s["n_declined"]))
        md.append("")
        if p.get("n_frames"):
            md += ["Perception:", "```", format_perception(p), "```", ""]
        md += ["### Worst 10 cases", "", "| trial | cultivar | stage | wet | light | accel | state |"
               " peak kPa | why | trace |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in worst_cases(rows):
            tr = os.path.join(r.get("run_dir", ""), "traces", "trial_%04d.csv" % int(r["trial"]))
            md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | [trace](%s) |" % (
                r["trial"], r["cultivar"], r["stage"], r["wet"], r.get("lighting", ""),
                r["accel_level"], r["final_state"], r.get("peak_pressure_kPa", ""),
                (r.get("failure_reason") or "")[:140].replace("|", "/"),
                tr if os.path.exists(tr) else "(no trace: not attempted)"))
        md.append("")
    md += ["## Metric definitions", "",
           "- grasp_success: successes / in-scope trials; a DECLINE is a failure.",
           "- bruise_crush_rate, slip_drop_rate: over attempted (not declined) trials.",
           "- Out-of-scope fruit (wider than the 75 mm jaw, option c) are excluded and counted.",
           "- Pad force is the commanded force; pressure and damage are modelled (FL-2);",
           "  slip/drop/acceleration are measured in the simulator."]
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(md) + "\n")
    body = "\n".join(md)
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Fruit suite report</title>"
            "<style>body{font-family:sans-serif;max-width:1100px;margin:auto;padding:16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 6px;"
            "font-size:13px}</style></head><body><pre style='white-space:pre-wrap'>%s</pre>"
            % html.escape(body)
            + "".join("<h3>%s</h3><img src='heatmap_%s.png'>" % (lb, lb) for lb in runs)
            + "</body></html>")
    open(os.path.join(out_dir, "report.html"), "w").write(page)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    return summ


# ------------------------------------------------- v5 step 3: friction sweep
SWEEP_GOALS = dict(success=0.95, slip=0.03, bruise=0.02)


def sweep_points(rows):
    """One mu point: success over in-scope trials (declines and bench faults
    are failures), slip/drop and bruise/crush over attempted trials."""
    g = grasp_summary(rows)
    att = [r for r in rows if _b(r.get("in_scope")) and r.get("final_state") not in NOT_ATTEMPTED]
    ct = [_f(r.get("robot_cycle_s")) for r in att if _b(r.get("success")) and _f(r.get("robot_cycle_s"))]
    return dict(n=g["n_in_scope"], success=g["grasp_success"], success_ci95=g["grasp_success_ci95"],
                declines=g["n_declined"], slip=g["slip_drop_rate"], slip_ci95=g["slip_drop_ci95"],
                bruise=g["bruise_crush_rate"], bench_faults=g["n_bench_fault"],
                robot_cycle_med_s=round(float(np.median(ct)), 2) if ct else None)


def _passes(pt):
    return (pt["success"] is not None and pt["success"] >= SWEEP_GOALS["success"]
            and (pt["slip"] or 0.0) <= SWEEP_GOALS["slip"] and (pt["bruise"] or 0.0) <= SWEEP_GOALS["bruise"])


def break_even(points):
    """points: {mu: point}. The friction below which the option stops meeting
    the goals. Returns (estimate, (lo, hi)): estimate = interpolated mu where
    success crosses 95 % between the lowest passing mu (all higher mu passing
    too) and the next lower one; lo = the highest mu whose Wilson upper bound
    is below 95 % (shown to fail), hi = that lowest passing mu. None where the
    sweep does not reach it."""
    mus = sorted(points)
    hi = None
    for m in reversed(mus):
        if _passes(points[m]):
            hi = m
        else:
            break
    if hi is None:
        return None, (None, None)
    below = [m for m in mus if m < hi]
    lo = max((m for m in below if (points[m]["success_ci95"][1] or 0) < SWEEP_GOALS["success"]),
             default=None)
    if not below:
        return hi, (lo, hi)
    m0 = below[-1]
    s0, s1 = points[m0]["success"] or 0.0, points[hi]["success"]
    est = m0 + (hi - m0) * ((SWEEP_GOALS["success"] - s0) / (s1 - s0)) if s1 > s0 else hi
    return round(est, 4), (lo, hi)


def friction_sweep(root):
    """root/<option>/mu_<value>/aware_trials.csv + root/manifest.json."""
    man = json.load(open(os.path.join(root, "manifest.json")))
    out = {}
    for opt, meta in man["options"].items():
        pts = {}
        d = os.path.join(root, opt)
        for sub in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            path = os.path.join(d, sub, "aware_trials.csv")
            if sub.startswith("mu_") and os.path.exists(path):
                pts[float(sub[3:])] = sweep_points(load(path))
        est, (lo, hi) = break_even(pts) if pts else (None, (None, None))
        out[opt] = dict(meta, points=pts, break_even_mu=est, break_even_bracket=[lo, hi])
    return out


def measured_wet_mu(biophysics_yaml, material):
    """(min mean, min lower-95 %) over measured wet stages, or (None, None)."""
    import yaml
    fr = yaml.safe_load(open(biophysics_yaml))["fruit_handling"]["friction"]
    m = ((fr.get("measured") or {}).get(material) or {}).get("wet") or {}
    if not fr.get("use_measured") or not m:
        return None, None
    return (min(float(v["mu"]) for v in m.values()),
            min(float(v["ci95_low"]) for v in m.values()))


def friction_decision(sw, biophysics_yaml=None):
    """Lowest break-even mu wins (passes under the most pessimistic
    friction). With measurements: each option's verdict at its OWN
    material's measured wet mu (lower 95 % bound vs the bracket)."""
    lines = ["| option | pad | hardware | break-even mu (bracket) | as wet factor | "
             "robot cycle at mu 0.34 | verdict at measured mu |", "|---|---|---|---|---|---|---|"]
    ranked = sorted(sw, key=lambda o: (sw[o]["break_even_mu"] is None, sw[o]["break_even_mu"] or 9))
    for o in ranked:
        v = sw[o]
        be, (lo, hi) = v["break_even_mu"], v["break_even_bracket"]
        verdict = "-"
        if biophysics_yaml:
            mean, low = measured_wet_mu(biophysics_yaml, v["pad_material"])
            if mean is None:
                verdict = "not measured"
            elif hi is not None and low >= hi:
                verdict = "PASS (measured lower 95 %% %.3f >= %.3f)" % (low, hi)
            elif be is None or (lo is not None and mean <= lo):
                verdict = "FAIL (measured %.3f)" % mean
            else:
                verdict = "INCONCLUSIVE (measured %.3f, lower 95 %% %.3f in the bracket): " \
                          "rerun the sweep near it" % (mean, low)
        p34 = v["points"].get(0.34) or {}
        lines.append("| %s | %s | %s | %s (%s - %s) | %s | %s | %s |" % (
            o, v["pad_material"], v["hardware"], "-" if be is None else "%.3f" % be,
            "-" if lo is None else lo, "-" if hi is None else hi,
            "-" if be is None else "%.2f" % (be / v["dry_mu"]), p34.get("robot_cycle_med_s", "-"),
            verdict))
    return ranked, "\n".join(lines)


def friction_main(argv=None):
    """fruit_friction_decide <sweep_root> [--measured BIOPHYSICS_YAML]"""
    import argparse
    ap = argparse.ArgumentParser(description=friction_main.__doc__)
    ap.add_argument("root")
    ap.add_argument("--measured", nargs="?", const="", default=None,
                    help="use measured wet mu from this biophysics YAML (default: the "
                         "source-tree tomato_biophysics.yaml)")
    a = ap.parse_args(argv)
    yml = None
    if a.measured is not None:
        yml = a.measured or os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..",
                                         "..", "sim", "tomato_plantation_description", "config",
                                         "tomato_biophysics.yaml")
    sw = friction_sweep(a.root)
    md = ["# Friction robustness sweep", "",
          "True wet pad-skin mu swept (`mu_wet_true`); the planner keeps the table value. "
          "Goals per point: success >= 0.95, slip <= 0.03, bruise <= 0.02.", ""]
    for o, v in sw.items():
        md += ["## %s" % o, "", "| mu | n | success (95 % CI) | declines | slip (95 % CI) | bruise "
               "| bench faults | robot cycle med s |", "|---|---|---|---|---|---|---|---|"]
        for m, pt in sorted(v["points"].items()):
            md.append("| %.2f | %d | %.3f (%s - %s) | %d | %.3f (%s - %s) | %.3f | %d | %s |" % (
                m, pt["n"], pt["success"] or 0, *pt["success_ci95"], pt["declines"],
                pt["slip"] or 0, *pt["slip_ci95"], pt["bruise"] or 0, pt["bench_faults"],
                pt["robot_cycle_med_s"]))
        md.append("")
    ranked, table = friction_decision(sw, yml)
    md += ["## Decision (lowest break-even mu first)", "", table, ""]
    text = "\n".join(md)
    open(os.path.join(a.root, "friction_decision.md"), "w").write(text)
    json.dump(sw, open(os.path.join(a.root, "friction_sweep.json"), "w"), indent=1, default=str)
    print(text)
    return 0


def main():
    run = sys.argv[1]
    s = perception_summary(load(run.rstrip("/") + "/trials.csv"))
    print(json.dumps(s, indent=1) if "--json" in sys.argv else format_perception(s))


if __name__ == "__main__":
    main()
