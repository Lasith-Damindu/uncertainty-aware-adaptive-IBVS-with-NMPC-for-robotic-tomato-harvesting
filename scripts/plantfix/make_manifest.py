#!/usr/bin/env python3
"""Index a plantfix results root into MANIFEST.json: one entry per run with
what it ran and what it measured (reproducibility, user decision 2026-10-28).

A run made since the harness started recording (settle.json "manifest") keeps
its own record: the main checkout's commit, its dirty files and the SHA-256 of
every input. An older run gets a RECONSTRUCTED entry -- the last commit at or
before the run finished -- marked so: its dirty state and inputs are unknown,
and it must not be mixed with recorded runs as if it were one.

Usage: make_manifest.py [RESULTS_ROOT]   (default $PLANTFIX_RESULTS)"""
import glob
import json
import os
import subprocess
import sys
import time

REPO = "/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"


def commit_at(epoch):
    out = subprocess.run(["git", "-C", REPO, "log", "-1", "--format=%H",
                          "--before=@%d" % int(epoch)], capture_output=True, text=True)
    return out.stdout.strip() or None


def summary(j):
    bends = []
    for b in j.get("bend") or []:
        pl = (b.get("knuckle") or {}).get("plugin") or {}
        bends.append(dict(fruit=b.get("fruit"), untestable=bool(b.get("untestable")),
                          broke=b.get("broke"),
                          ratio=(b.get("knuckle") or {}).get("ratio_max_before_break"),
                          ratio_plugin=pl.get("ratio_peak_M"),
                          ratio_plugin_raw=pl.get("ratio_peak_M_raw")))
    return dict(valid=j.get("valid"), invalid_reason=j.get("invalid_reason"),
                static_log=j.get("static_log"),
                spontaneous=len(j.get("spontaneous_detach") or []),
                knock_on=len(j.get("knock_on") or []), bends=bends)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        "PLANTFIX_RESULTS", "/home/jetson/ros2_ws/results/fruit_v6/plantfix")
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "settle.json"), recursive=True)):
        d = os.path.dirname(f)
        j = json.load(open(f))
        rec = dict(path=os.path.relpath(d, root), args=j.get("extra"), anchors=j.get("anchors"),
                   result=summary(j))
        if j.get("manifest"):
            rec["provenance"] = dict(kind="recorded", **j["manifest"])
        else:
            end = os.path.getmtime(f)
            rec["provenance"] = dict(kind="reconstructed: dirty state and inputs unknown",
                                     commit=commit_at(end),
                                     finished_wall=time.strftime("%Y-%m-%dT%H:%M:%S",
                                                                 time.localtime(end)))
        runs[rec["path"]] = rec
    out = os.path.join(root, "MANIFEST.json")
    json.dump(dict(root=root, written=time.strftime("%Y-%m-%dT%H:%M:%S"), runs=runs),
              open(out, "w"), indent=1, sort_keys=True)
    kinds = [r["provenance"]["kind"].split(":")[0] for r in runs.values()]
    print("%s: %d runs (%d recorded, %d reconstructed)" % (
        out, len(runs), kinds.count("recorded"), kinds.count("reconstructed")))


if __name__ == "__main__":
    main()
