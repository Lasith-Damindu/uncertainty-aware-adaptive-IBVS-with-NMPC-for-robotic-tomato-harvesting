#!/usr/bin/env python3
"""Episode bag -> summary.json, every time in SIM seconds.

    python3 summarize_episode.py <episode_dir>        # inside ros2_humble

Receive time (the bag's timestamp) is mapped to sim time through the recorded
/clock (report Sec. VI-B). Nothing here is tuned or thresholded: it reports what
the topics carried, and says "absent" when a topic carried nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import rosbag2_py

WANT = {
    "/clock", "/grasp_sequencer/stage", "/grasp_sequencer/result",
    "/grasp_sequencer/metrics_json", "/grasp_sequencer/timing",
    "/grasp_sequencer/search_sweep", "/hybrid_node/converged", "/hybrid_node/state",
    "/arm_velocity_controller/commands", "/tactile_node/pad_force",
    "/gripper/left/load", "/gripper/right/load", "/abscission_node_enhanced/events",
    "/abscission_node_enhanced/breaking_enabled", "/fruit_field/events",
    "/tomato_detector/detections", "/joint_states", "/occlusion_meter/occlusion",
}


def read(bag_dir):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    out = {k: [] for k in WANT}
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic in WANT:
            out[topic].append((t_ns * 1e-9, deserialize_message(data, get_message(types[topic]))))
    return out


def sim_mapper(clock):
    """Receive time -> sim time, by interpolating the recorded /clock."""
    if not clock:
        return None
    rx = np.array([t for t, _ in clock])
    sim = np.array([m.clock.sec + m.clock.nanosec * 1e-9 for _, m in clock])
    return lambda t: float(np.interp(t, rx, sim))


def main(ep):
    ep = Path(ep)
    d = read(ep / "bag")
    to_sim = sim_mapper(d["/clock"])
    if to_sim is None:
        raise SystemExit("no /clock in the bag; sim time cannot be recovered")
    S = {"episode": ep.name, "time_base": "sim seconds via /clock"}
    meta = dict(l.split(": ", 1) for l in (ep / "meta.txt").read_text().splitlines() if ": " in l)
    S["meta"] = meta

    # stages: list of (t_sim, name, detail) and durations between consecutive stages
    st = [(to_sim(t), *m.data.split("|", 1)) for t, m in d["/grasp_sequencer/stage"]]
    st = [(t, n, rest[0] if rest else "") for t, n, *rest in st]
    S["stages"] = [{"t": round(t, 3), "stage": n, "detail": x[:300]} for t, n, x in st]
    dur = {}
    for (t0, n, _), (t1, _, _) in zip(st, st[1:]):
        dur[n] = dur.get(n, 0.0) + (t1 - t0)
    S["stage_time_s"] = {k: round(v, 3) for k, v in dur.items()}
    S["sim_span_s"] = round(to_sim(d["/clock"][-1][0]) - to_sim(d["/clock"][0][0]), 3)

    S["result"] = [m.data for _, m in d["/grasp_sequencer/result"]]
    S["metrics_json"] = [json.loads(m.data) if m.data.startswith("{") else m.data
                         for _, m in d["/grasp_sequencer/metrics_json"]][-1:] or "absent"
    S["timing"] = [m.data for _, m in d["/grasp_sequencer/timing"]][-1:] or "absent"

    conv = [(to_sim(t), bool(m.data)) for t, m in d["/hybrid_node/converged"]]
    S["servo_converged_true_at"] = [round(t, 3) for t, c in conv if c]

    # commanded joint rate (velocity interface): max |cmd| overall and per stage
    def stage_at(t):
        cur = None
        for ts, n, _ in st:
            if ts <= t:
                cur = n
            else:
                break
        return cur
    rates = {}
    peak = (0.0, None, None)
    for t, m in d["/arm_velocity_controller/commands"]:
        v = np.abs(np.asarray(m.data, float))
        if not v.size:
            continue
        ts, k = to_sim(t), stage_at(to_sim(t))
        rates[k] = max(rates.get(k, 0.0), float(v.max()))
        if v.max() > peak[0]:
            peak = (float(v.max()), round(ts, 3), k)
    S["cmd_rate_max_rad_s"] = {"overall": round(peak[0], 4), "at_t": peak[1], "stage": peak[2],
                               "per_stage": {str(k): round(v, 4) for k, v in rates.items()}}

    pf = [max(m.data) for _, m in d["/tactile_node/pad_force"] if len(m.data)]
    S["peak_pad_force_N"] = round(float(max(pf)), 3) if pf else "absent"
    for side in ("left", "right"):
        loads = [float(np.linalg.norm([m.wrench.force.x, m.wrench.force.y, m.wrench.force.z]))
                 for _, m in d["/gripper/%s/load" % side]]
        S["peak_%s_load_N" % side] = round(max(loads), 3) if loads else "absent"

    S["abscission_events"] = [{"t": round(to_sim(t), 3), "event": m.data[:400]}
                              for t, m in d["/abscission_node_enhanced/events"]]
    S["detachment_count"] = sum(1 for e in S["abscission_events"]
                                if "detach" in e["event"].lower() and "spawn" not in e["event"].lower())
    S["breaking_enabled_at"] = [round(to_sim(t), 3) for t, m in d["/abscission_node_enhanced/breaking_enabled"]
                                if getattr(m, "data", False)]

    det = [to_sim(t) for t, _ in d["/tomato_detector/detections"]]
    S["detector_rate_hz_sim"] = (round((len(det) - 1) / (det[-1] - det[0]), 3)
                                 if len(det) > 1 and det[-1] > det[0] else "absent")
    S["occlusion_messages"] = len(d["/occlusion_meter/occlusion"])
    (ep / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print(json.dumps({k: S[k] for k in ("sim_span_s", "result", "stage_time_s",
                                        "cmd_rate_max_rad_s", "peak_pad_force_N",
                                        "detachment_count")}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
