#!/usr/bin/env python3
"""pick_place part B: what each finger touched before a contact abort, the
force at first contact and the abort latency. Reads pp_contact_logger.py's
contacts.jsonl and the run's stage timeline (recorder xlsx or run.log).

For every contact_retreat (= a tripped contact guard) it reports, in the
window [grasp stage start, trip + 0.2 s]:
  first touch   -- first contact message per finger, with the collision names;
  first load    -- first load sample >= --first-n (default 0.2 N);
  over limit    -- first load sample >= the guard threshold (2.5 N);
  peak          -- largest load sample;
  latency       -- first load -> over limit, and over limit -> trip stage.
Usage: analyse_contacts.py PP_DIR [--first-n 0.2] [--limit 2.5]"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xlsx_rows import rows  # noqa: E402


def arg(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def clock_offset(xlsx, ev):
    import numpy as np
    tac = np.array([[float(v) for v in r[:2]] for r in list(rows(xlsx, "tactile"))[1:] if r and r[0]])
    L = np.array([[e["t"], e["n"]] for e in ev if e["kind"] == "load" and e["side"] == "left"])
    if len(tac) < 10 or len(L) < 10:
        return 0.0
    grid = np.arange(tac[0, 0], tac[-1, 0], 0.02)
    rec = np.interp(grid, tac[:, 0], tac[:, 1])
    offs = np.arange(-10.0, 10.0001, 0.02)
    err = [np.mean((np.interp(grid + o, L[:, 0], L[:, 1], left=0, right=0) - rec) ** 2) for o in offs]
    return float(offs[int(np.argmin(err))])


def main():
    d = sys.argv[1]
    first_n, limit = arg("--first-n", 0.2), arg("--limit", 2.5)
    ev = [json.loads(l) for l in open(os.path.join(d, "contacts.jsonl"))]
    xl = glob.glob(os.path.join(d, "run_*.xlsx"))
    stages = [(float(r[0]), r[1]) for r in list(rows(xl[0], "stages"))[1:] if r and r[0]] if xl else []
    # The recorder's t_sim is seconds since IT started; the logger stamps
    # /clock. Offset found by aligning the two left-finger force traces.
    off = clock_offset(xl[0], ev) if xl else 0.0
    print("recorder -> /clock offset %+.2f s (left-finger force traces aligned)" % off)
    stages = [(t + off, s) for t, s in stages]
    grasp = [t for t, s in stages if s == "grasp"]
    for t_trip in [t for t, s in stages if s == "contact_retreat"]:
        t0 = max([t for t in grasp if t <= t_trip], default=t_trip - 2.0)
        w = [e for e in ev if t0 <= e["t"] <= t_trip + 0.2]
        print("== contact abort at sim %.3f (grasp stage from %.3f)" % (t_trip, t0))
        for side in ("left", "right"):
            touch = [e for e in w if e["side"] == side and e["kind"] == "contact"]
            load = [e for e in w if e["side"] == side and e["kind"] == "load"]
            names = sorted({tuple(sorted((c[0], c[1]))) for e in touch for c in e["c"]})
            fl = next((e for e in load if e["n"] >= first_n), None)
            ol = next((e for e in load if e["n"] >= limit), None)
            pk = max(load, key=lambda e: e["n"], default=None)
            print("  %-5s first touch %s; touched: %s" % (
                side, "t=%.3f" % touch[0]["t"] if touch else "none",
                "; ".join(" <-> ".join(p) for p in names[:6]) or "-"))
            print("        first load >= %.1f N: %s | >= %.1f N: %s | peak %s" % (
                first_n, "t=%.4f %.2f N" % (fl["t"], fl["n"]) if fl else "none",
                limit, "t=%.4f %.2f N" % (ol["t"], ol["n"]) if ol else "none",
                "%.2f N at t=%.4f" % (pk["n"], pk["t"]) if pk else "none"))
            if fl and ol:
                print("        latency: first load -> over limit %.1f ms; over limit -> trip "
                      "stage %.1f ms" % (1000 * (ol["t"] - fl["t"]), 1000 * (t_trip - ol["t"])))


if __name__ == "__main__":
    main()
