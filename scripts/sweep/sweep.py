#!/usr/bin/env python3
"""Drive the whole matrix. ONE HUNG COMBINATION MUST NEVER ABORT THE SWEEP.

Every combo is a separate `run_combo.py` process under an OUTER wall-clock cap,
so even a driver that wedges is killed and recorded rather than stalling the
campaign. Results are appended to results.jsonl as each combo finishes, so the
sweep can be inspected -- and resumed -- while it is still running.
"""
import argparse
import json
import os
import subprocess
import sys
import time

WS = "/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"
RUNNER = os.path.join(WS, "scripts", "sweep", "run_combo.py")
WS_KILL = os.path.join(WS, "scripts", "ws_kill.sh")

#: crop -> (window_s, probe offsets). DERIVED FROM WHAT THE CROP COSTS, not one
#: number for everything: `density` asks for every anchor the scene's table
#: declares (112 on tomato_plant_aoc), and each fruit costs a spawn plus a
#: confirmed weld sever -- MEASURED at 1.6..4.1 s each -- so the crop alone can
#: outlast the window a `harvest` run needs end to end. D-49 already measured
#: this crop stalling physics on this hardware; a short window would report
#: that as "nothing came up" and hide which of the two it was.
WINDOWS = {
    "harvest": (250.0, "130,235"),
    "perception": (320.0, "170,300"),
    "density": (520.0, "260,500"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--only", default="", help="comma-separated combo ids")
    ap.add_argument("--tiers", default="tier1,tier2")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    # PREFLIGHT FIRST. An 11-hour campaign must not start against a workspace
    # where a node cannot even be imported -- `ros2 launch` would report each
    # one as a single "process has died" line and run all 91 combinations
    # anyway. This happened once; see scripts/sweep/preflight.py.
    pf = subprocess.run(
        ["python3", os.path.join(WS, "scripts", "sweep", "preflight.py")],
        capture_output=True, text=True, timeout=600)
    print(pf.stdout, flush=True)
    if pf.returncode != 0:
        print("REFUSING TO SWEEP: preflight failed.\n" + pf.stderr, flush=True)
        return 2

    m = json.load(open(a.matrix))
    combos = []
    if "tier1" in a.tiers:
        combos += m["combos"]
    if "tier2" in a.tiers:
        combos += m["tier2"]
    if a.only:
        want = set(x.strip() for x in a.only.split(",") if x.strip())
        combos = [c for c in combos if c["combo_id"] in want]

    os.makedirs(a.outdir, exist_ok=True)
    resfile = os.path.join(a.outdir, "results.jsonl")
    done = set()
    if a.resume and os.path.exists(resfile):
        for line in open(resfile):
            try:
                done.add(json.loads(line)["combo_id"])
            except Exception:                              # noqa: BLE001
                pass

    t_start = time.time()
    for i, c in enumerate(combos, 1):
        cid = c["combo_id"]
        if cid in done:
            print("[%d/%d] %s SKIP (already in results.jsonl)"
                  % (i, len(combos), cid), flush=True)
            continue
        window, probes = WINDOWS.get(c.get("crop", "harvest"),
                                     WINDOWS["harvest"])
        # The outer cap is the window plus a fixed allowance for everything the
        # runner does around it -- pre-clean, two probes, the SIGINT/SIGTERM/
        # SIGKILL escalation and ws_kill. If the runner exceeds even that it is
        # itself wedged, and the point of this cap is that the SWEEP survives.
        outer = window + 420.0
        t0 = time.time()
        cmd = ["python3", RUNNER, "--combo", json.dumps(c),
               "--outdir", a.outdir, "--window", str(window),
               "--probe-at", probes]
        rec = {"combo_id": cid, "combo": c, "window_s": window}
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=outer)
            rec["runner_rc"] = p.returncode
            try:
                rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
            except Exception:                              # noqa: BLE001
                rec["runner_stdout"] = p.stdout[-3000:]
                rec["runner_stderr"] = p.stderr[-3000:]
        except subprocess.TimeoutExpired:
            rec["runner_rc"] = 124
            rec["sweep_note"] = ("run_combo.py itself exceeded %.0f s and was "
                                 "killed; the sweep continued" % outer)
            subprocess.run(["bash", WS_KILL, "--quiet"], timeout=240)
        except Exception as exc:                           # noqa: BLE001
            rec["runner_rc"] = 125
            rec["sweep_note"] = repr(exc)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        with open(resfile, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        el = time.time() - t_start
        print("[%d/%d] %s  %.0fs  rc=%s known=%s  (elapsed %.1f h)"
              % (i, len(combos), cid, rec["elapsed_s"], rec.get("runner_rc"),
                 ",".join(rec.get("known", [])) or "-", el / 3600.0),
              flush=True)
    print("SWEEP DONE in %.2f h" % ((time.time() - t_start) / 3600.0),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
