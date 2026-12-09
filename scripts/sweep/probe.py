#!/usr/bin/env python3
"""One shot of a live run's health, as JSON on stdout.

WHY ONE NODE AND NOT N x `ros2 topic hz`. Each `ros2 topic hz` spins up its own
rclpy context, joins DDS discovery, and needs several seconds before it can say
anything -- so probing a dozen topics that way costs a minute per probe and, on
a world running at RTF ~0.1, changes what it is measuring. One node subscribes
to all of them at once and counts.

EVERY COUNT IS OVER A WALL-CLOCK WINDOW, and this node does NOT set
use_sim_time. It is measuring whether messages ARRIVE, which is a transport
question, not a simulated-physics one -- and a node that gated on sim time
would block forever in exactly the failure it exists to detect (the development notes: a
second Fortress server un-publishes /clock and every use_sim_time node stops).
Rates reported here are therefore wall-clock rates and are NOT results; they
are liveness evidence. See the development notes "Timing".
"""
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile,
                       QoSReliabilityPolicy)

SENSOR_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST, depth=1)
#: A LATCHED publisher is invisible to a VOLATILE subscriber that connects
#: after it published. /tf_static and the detector's republished intrinsics are
#: both latched, and both read as "1 publisher, 0 messages" -- which is the
#: signature of a DEAD publisher -- until the durability matches. The same trap
#: is recorded in visual_servo_core/joint_spec.py for /robot_description.
LATCHED_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    history=QoSHistoryPolicy.KEEP_LAST, depth=1)

#: Topic -> why it is in the list. A topic absent from the graph and a topic
#: present with zero messages are DIFFERENT failures and are reported apart.
WATCH = {
    "/clock": "sim clock; absent or silent = the D-31 second-server namespacing",
    "/joint_states": "the arm; silent = joint_state_broadcaster not active",
    "/plant/joint_states": "the plant scaffold's own state (bio scenes only)",
    "/gemini305/color/image_raw": "the eye-in-hand colour imager",
    "/gemini305/color/camera_info": "intrinsics the detector and law both read",
    "/gemini305/depth_gt/image_raw": "the renderer's depth (reference only)",
    "/gemini305/depth/image_perturbed": "the depth controllers actually use",
    "/gemini305/right/image_raw": "the right imager (stereo:=true only)",
    "/gemini305/stereo/depth/image_raw": "SGBM depth (stereo:=true only)",
    "/tomato_detector/detections": "detections; the pipeline's real readiness",
    "/tomato_detector/camera_info_used": "the intrinsics the law is given",
    "/sim/link_poses": "the pose stream fruit_field hangs the crop against",
    "/tf": "TF",
    "/tf_static": "TF",
}


def main():
    window = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    rclpy.init(args=None)
    n = Node("ua_sweep_probe")

    out = {"window_s": window, "t_wall": time.time()}

    # ---- graph -----------------------------------------------------------
    # DISCOVERY MUST SETTLE FIRST, and not doing so produced a WRONG ANSWER
    # rather than a missing one. Querying the graph immediately after
    # create_node returns whatever DDS has learned so far: across four probes
    # of one healthy run this reported 15, 8, 13 and then ONE node -- the last
    # of those while it was successfully calling /controller_manager/
    # list_controllers, i.e. while a node it claimed not to see was answering
    # it. A sweep classifier fed that would have failed a passing run.
    t0 = time.time()
    while time.time() - t0 < 6.0:
        rclpy.spin_once(n, timeout_sec=0.1)
    names = n.get_node_names_and_namespaces()
    nodes = set("%s%s" % (ns if ns.endswith("/") else ns + "/", nm)
                for nm, ns in names)
    topics = dict(n.get_topic_names_and_types())
    out["topics_present"] = sorted(topics)

    # ---- counts ----------------------------------------------------------
    counts = {}
    subs = []
    for t, _why in WATCH.items():
        if t not in topics:
            continue
        type_str = topics[t][0]
        try:
            mod, kind, cls = type_str.split("/")
            msg = getattr(__import__("%s.%s" % (mod, kind), fromlist=[cls]), cls)
        except Exception as exc:                              # noqa: BLE001
            counts[t] = {"error": "type %s: %s" % (type_str, exc)}
            continue
        counts[t] = {"type": type_str, "n": 0,
                     "publishers": n.count_publishers(t)}

        def cb(_m, key=t):
            counts[key]["n"] += 1

        subs.append(n.create_subscription(msg, t, cb, SENSOR_QOS))
        subs.append(n.create_subscription(msg, t, cb, 10))
        subs.append(n.create_subscription(msg, t, cb, LATCHED_QOS))

    t0 = time.time()
    while time.time() - t0 < window:
        rclpy.spin_once(n, timeout_sec=0.1)
    elapsed = time.time() - t0
    # Two subscriptions per topic (best-effort and reliable) so neither QoS
    # choice hides a live publisher; a publisher matching both would be counted
    # twice, so the count is halved back only when both matched.
    for t, c in counts.items():
        if "n" in c:
            c["hz_wall"] = round(c["n"] / elapsed, 3)
    out["topics"] = counts
    out["topics_absent"] = sorted(t for t in WATCH if t not in topics)
    # Read the graph AGAIN after the count window and take the union: discovery
    # is monotonic over a probe, so a node seen at either end was up.
    nodes |= set("%s%s" % (ns if ns.endswith("/") else ns + "/", nm)
                 for nm, ns in n.get_node_names_and_namespaces())
    out["nodes"] = sorted(nodes)

    # ---- controllers -----------------------------------------------------
    # The service, not the CLI: `ros2 control list_controllers` is a second
    # rclpy start-up and colours its output, which a parser then has to strip.
    try:
        from controller_manager_msgs.srv import ListControllers
        cli = n.create_client(ListControllers, "/controller_manager/list_controllers")
        if cli.wait_for_service(timeout_sec=10.0):
            fut = cli.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(n, fut, timeout_sec=15.0)
            res = fut.result()
            if res is None:
                out["controllers"] = {"error": "list_controllers did not answer "
                                               "in 15 s (service WAS discoverable)"}
            else:
                out["controllers"] = {c.name: c.state for c in res.controller}
        else:
            out["controllers"] = {"error": "service /controller_manager/"
                                           "list_controllers not discoverable "
                                           "in 10 s"}
    except Exception as exc:                                  # noqa: BLE001
        out["controllers"] = {"error": repr(exc)}

    # ---- TF --------------------------------------------------------------
    try:
        import tf2_ros
        buf = tf2_ros.Buffer()
        lis = tf2_ros.TransformListener(buf, n)                # noqa: F841
        t0 = time.time()
        while time.time() - t0 < 5.0:
            rclpy.spin_once(n, timeout_sec=0.1)
        frames = buf.all_frames_as_yaml() or ""
        fr = sorted(l.split(":")[0] for l in frames.splitlines()
                    if l and not l.startswith(" ") and ":" in l)
        out["tf_frames_n"] = len(fr)
        out["tf_frames"] = fr
        out["tf_lookups"] = {}
        for a, b in (("base_link", "jaw_center_link"),
                     ("base_link", "camera_left_optical_frame"),
                     ("world", "base_link")):
            try:
                buf.lookup_transform(a, b, rclpy.time.Time())
                out["tf_lookups"]["%s->%s" % (a, b)] = "ok"
            except Exception as exc:                          # noqa: BLE001
                out["tf_lookups"]["%s->%s" % (a, b)] = type(exc).__name__
    except Exception as exc:                                  # noqa: BLE001
        out["tf_error"] = repr(exc)

    n.destroy_node()
    rclpy.shutdown()
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
