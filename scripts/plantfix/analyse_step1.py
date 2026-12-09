"""Step 1 phase 1 before/after table. Before: the overnight runs (v_*,
bendtest, base_new; node-side check, copied dampers, shells). After: chain2
(v3_*, base_v3; in-simulation check, derived dampers, no shells).

Per run: spontaneous drops, static time (or not static by settle_max_s).
Per bent fruit: knuckle peak / limit (harness 200 Hz log; plugin's exact peak
when there is one), +-5 %, swing (half range of the detrended knuckle moment
in the 4 s before the limit, / limit), release delay (plugin: first step over
the envelope to the sever, incl. dt; velocity signature: release_delay.py)."""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from release_delay import release  # noqa: E402

S = os.environ.get("PLANTFIX_RESULTS", "/home/jetson/ros2_ws/results/fruit_v6/plantfix")


def swing(path, lim, cross):
    R = [json.loads(l) for l in open(path)]
    t = np.array([r["sim"] for r in R])
    M = np.array([r["M"] for r in R])
    w = (t > cross - 4.0) & (t < cross - 0.2)
    if w.sum() < 20:
        return None
    res = M[w] - np.polyval(np.polyfit(t[w], M[w], 1), t[w])
    return float((res.max() - res.min()) / 2.0 / lim)


def rest_swing(path, lim, span=2.0):
    """Residual motion when the bend starts (applied torque < 10 % of the
    limit): half range of the knuckle moment over the log's first `span` s,
    detrended, / limit. Unlike `swing`, not mixed with the test's own
    dynamics near the limit (a light fruit flips onto its pj stops)."""
    R = [json.loads(l) for l in open(path)]
    t = np.array([r["sim"] for r in R])
    M = np.array([r["M"] for r in R])
    w = t < t[0] + span
    if w.sum() < 20:
        return None
    res = M[w] - np.polyval(np.polyfit(t[w], M[w], 1), t[w])
    return float((res.max() - res.min()) / 2.0 / lim)


def runs(prefix):
    out = []
    for d in sorted(glob.glob(os.path.join(S, prefix))):
        f = os.path.join(d, "settle.json")
        if not os.path.isdir(d) or not os.path.exists(f):
            continue
        j = json.load(open(f))
        st = j.get("status", "")
        mm = re.search(r"detached=(\d+)", st)
        sl = j.get("static_log") or ""
        ms = re.search(r"at sim t=([\d.]+)s", sl)
        row = dict(run=os.path.basename(d), valid=j.get("valid"),
                   spont=len(j.get("spontaneous_detach") or []),
                   detached_at_end=int(mm.group(1)) if mm else None,
                   static=(round(float(ms.group(1)) - j["sim_at_ready"], 1) if ms else
                           ("NOT" if "NOT static" in sl else None)),
                   bends=[])
        lim = j.get("bend_limit_Nm")
        for b in j.get("bend") or []:
            if b.get("untestable"):
                row["bends"].append(dict(fruit=b.get("fruit"), untestable=True))
                continue
            k = b.get("knuckle") or {}
            p = os.path.join(d, "knuckle_%s.jsonl" % b["fruit"])
            cross, rel = release(p, lim) if os.path.exists(p) else (None, None)
            pl = k.get("plugin") or {}
            # break_eval sim: the harness stamps samples by RECEIPT and the
            # detach event can overtake the last joint states, so its "max
            # before the event" may cut the peak off; up to the plugin's
            # exact sever step instead. +-5 % is judged on the plugin's
            # step-exact knuckle moment; the harness's 200 Hz log cross-checks.
            within = k.get("within_5pct")
            h_ratio = k.get("ratio_max_before_break")
            if pl.get("t_sever") is not None and os.path.exists(p):
                Ms = [json.loads(l) for l in open(p)]
                pre = [r["M"] for r in Ms if r["sim"] <= pl["t_sever"] + 1e-9]
                h_ratio = round(max(pre) / lim, 4) if pre else None
                within = bool(b.get("broke")) and 0.95 <= pl["ratio_peak_M"] <= 1.05
            row["bends"].append(dict(
                fruit=b["fruit"], broke=b.get("broke"),
                ratio=h_ratio, ratio_plugin=pl.get("ratio_peak_M"),
                within=within,
                swing=swing(p, lim, cross) if cross is not None else None,
                rest_swing=rest_swing(p, lim) if os.path.exists(p) else None,
                delay_plugin=pl.get("delay_s"), steps_over=pl.get("steps_over"),
                delay_release=None if rel is None or cross is None else round(rel - cross, 4)))
        out.append(row)
    return out


if __name__ == "__main__":
    for label, pats in (("BEFORE", ["bendtest", "base_new", "v_cherry_0?", "v_truss_tov_0?"]),
                        ("AFTER", ["plugin_smoke", "base_v3", "v3_cherry_0?", "v3_truss_tov_0?"])):
        print("==", label)
        rows = sum((runs(p) for p in pats), [])
        for r in rows:
            print("%-18s valid=%s spont=%s static=%s %s" % (
                r["run"], r["valid"], r["spont"], r["static"],
                "; ".join("%s %s x%s%s swing=%s rest=%s delay p=%s r=%s" % (
                    b["fruit"], "UNTESTABLE" if b.get("untestable") else
                    ("PASS" if b["within"] else "FAIL"), b.get("ratio"),
                    "/%s" % b["ratio_plugin"] if b.get("ratio_plugin") else "",
                    None if b.get("swing") is None else "%.3f" % b["swing"],
                    None if b.get("rest_swing") is None else "%.4f" % b["rest_swing"],
                    b.get("delay_plugin"), b.get("delay_release")) for b in r["bends"])))
        json.dump(rows, open(os.path.join(S, "step1_%s.json" % label.lower()), "w"), indent=1)
