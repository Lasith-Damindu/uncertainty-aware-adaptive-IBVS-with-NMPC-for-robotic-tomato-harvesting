#!/usr/bin/env python3
"""Load real knuckle break measurements into the abscission ripeness hook.

Protocol and CSV columns: docs/fruit_layer/knuckle_break_protocol.md.
Moment per fruit M = force_N * lever_mm / 1000 * sin(angle_deg); only rows
that broke at the knuckle count. Per ripeness stage of one cultivar it
reports n / median / mean / SD and, with --write, sets
fruit_physics.yaml pedicel_failure.bending_limit_by_stage_nm to the MEDIAN
of every stage with at least --min-n breaks, marked source: measured.

Usage: load_knuckle_measurements.py CSV --cultivar NAME [--write] [--min-n 5]
"""
import argparse
import csv
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHYS = os.path.join(os.path.dirname(HERE), "config", "fruit_physics.yaml")
STAGES = ("green", "breaker", "turning", "pink", "light_red", "red")


def moments(rows, cultivar):
    """{stage: [M N m]} for the cultivar's knuckle breaks."""
    out = {}
    for r in rows:
        if r["cultivar"].strip() != cultivar or r["break_location"].strip() != "knuckle":
            continue
        stage = r["ripeness"].strip()
        if stage not in STAGES:
            raise ValueError("ripeness %r is not one of %s" % (stage, STAGES))
        M = (float(r["force_N"]) * float(r["lever_mm"]) * 1e-3
             * math.sin(math.radians(float(r.get("angle_deg") or 90.0))))
        out.setdefault(stage, []).append(M)
    return out


def summary(per_stage, min_n):
    return {s: dict(n=len(v), median=st.median(v), mean=st.mean(v),
                    sd=st.stdev(v) if len(v) > 1 else 0.0, used=len(v) >= min_n)
            for s, v in per_stage.items()}


def write(summ, src):
    """Replace the two hook lines in fruit_physics.yaml, keeping every comment."""
    text = open(PHYS).read()
    used = {s: round(v["median"], 5) for s, v in summ.items() if v["used"]}
    new = "{%s}" % ", ".join("%s: %s" % (s, used[s]) for s in STAGES if s in used)
    text, n1 = re.subn(r"(\n    bending_limit_by_stage_nm: ).*", r"\g<1>" + new, text)
    text, n2 = re.subn(r'(\n    bending_limit_by_stage_source: ).*',
                       r'\g<1>"%s"' % src.replace('"', "'"), text)
    if n1 != 1 or n2 != 1:
        raise SystemExit("fruit_physics.yaml has no ripeness hook lines to replace")
    open(PHYS, "w").write(text)
    return used


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--cultivar", required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-n", type=int, default=5)
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv)))
    summ = summary(moments(rows, a.cultivar), a.min_n)
    for s in STAGES:
        if s in summ:
            v = summ[s]
            print("%-9s n=%2d median %.4f mean %.4f sd %.4f N m%s" % (
                s, v["n"], v["median"], v["mean"], v["sd"],
                "" if v["used"] else "  (< %d knuckle breaks: not used)" % a.min_n))
    if a.write:
        src = "measured: %s, %s, n per stage %s" % (
            os.path.basename(a.csv), a.cultivar,
            {s: v["n"] for s, v in summ.items() if v["used"]})
        print("written:", write(summ, src))
    return 0


if __name__ == "__main__":
    sys.exit(main())
