#!/usr/bin/env python3
"""End-to-end latency from an episode bag (readiness T5.2).

    latency_report.py <episode_dir> [--law hybrid]

Joins /tomato_detector/timing and /<law>_node/timing by the frame's acquisition
stamp and reports, in WALL seconds (realtime clock, one machine):
    queue    image received -> detection processing starts (TF wait)
    detect   processing start -> detections published
    control  detections published -> the servo's command for that frame
    total    image received -> command
Median and p95 over every frame the servo commanded. NOT covered: exposure,
rendering and transport before the detector receives the image (on hardware the
driver's device stamps give that part). Wall-clock figures are only meaningful
with the clocks locked (nvpmodel -m 0, jetson_clocks); the report says which.
"""
import argparse
import json
import os
import sys

import numpy as np


def read(bag_dir, topics):
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import String
    r = SequentialReader()
    r.open(StorageOptions(uri=bag_dir, storage_id="sqlite3"), ConverterOptions("cdr", "cdr"))
    have = {t.name for t in r.get_all_topics_and_types()}
    r.set_filter(StorageFilter(topics=[t for t in topics if t in have]))
    out = {t: [] for t in topics}
    while r.has_next():
        topic, data, _ = r.read_next()
        out[topic].append(json.loads(deserialize_message(data, String).data))
    return out


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(x.size), median_ms=float(np.median(x) * 1e3),
                p95_ms=float(np.percentile(x, 95) * 1e3)) if x.size else dict(n=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--law", default="hybrid")
    a = ap.parse_args()
    det_t, law_t = "/tomato_detector/timing", "/%s_node/timing" % a.law
    rec = read(os.path.join(a.episode, "bag"), [det_t, law_t])
    det = {d["stamp_ns"]: d for d in rec[det_t]}
    rows = []
    for c in rec[law_t]:
        d = det.get(c["stamp_ns"])
        if d is not None:
            rows.append((d["t_start"] - d["t_recv"], d["t_done"] - d["t_start"],
                         c["t_cmd"] - d["t_done"], c["t_cmd"] - d["t_recv"]))
    meta = open(os.path.join(a.episode, "meta.txt")).read()
    clocks = next((l.split(": ", 1)[1] for l in meta.splitlines() if l.startswith("clocks:")),
                  "unknown")
    rep = dict(episode=a.episode, clocks=clocks, frames_detected=len(det),
               frames_commanded=len(rec[law_t]), frames_joined=len(rows))
    if rows:
        R = np.array(rows)
        for i, k in enumerate(("queue", "detect", "control", "total")):
            rep[k] = stats(R[:, i])
    json.dump(rep, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
