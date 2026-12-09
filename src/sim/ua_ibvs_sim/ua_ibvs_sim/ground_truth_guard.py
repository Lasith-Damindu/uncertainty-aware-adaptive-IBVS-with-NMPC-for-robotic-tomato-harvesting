#!/usr/bin/env python3
"""Fail if a RUNTIME node subscribes to simulator ground truth (readiness T1.7).

    ros2 run ua_ibvs_sim ground_truth_guard [--allow-oracle] [--wait 5]

Ground truth -- the simulator's own poses -- is for the simulator and for
scoring. A node that DECIDES what the robot does (perception, servo, sequencer,
command arbitration, the residual policy) must not read it, or every result
inflates by exactly what a real robot would not have (defect #8: grasp
verification, target identity and the weld choice all read /sim/link_poses).

The guard asks the live graph who subscribes to each ground-truth topic and
classifies each subscriber. Exit 0 = clean, 1 = a runtime node subscribes,
2 = the graph could not be read. `--allow-oracle` permits the oracle topics
for target_source:=oracle, which is a ground-truth perception mode by design.
"""
import argparse
import sys
import time

#: the simulator's ground-truth streams
GT_TOPICS = ("/sim/link_poses", "/sim/link_poses_all")
ORACLE_TOPICS = ("/sim/oracle_link_poses", "/sim/oracle_link_poses_all",
                 "/fruit_ground_truth/oracle_targets")

#: nodes that make runtime decisions. Everything else that subscribes is the
#: simulator itself, a simulated sensor, or scoring/recording.
RUNTIME_NODES = ("grasp_sequencer", "hybrid_node", "ibvs_node", "pbvs_node",
                 "tomato_detector", "uncertainty_node", "home_pose",
                 "arm_cmd_arbiter", "residual_policy")


def violations(subscribers, allow_oracle=False):
    """[(topic, node)] of runtime nodes among {topic: [node names]}."""
    out = []
    for topic, nodes in sorted(subscribers.items()):
        if allow_oracle and topic in ORACLE_TOPICS:
            continue
        for n in nodes:
            if n.lstrip("/").split("/")[-1] in RUNTIME_NODES:
                out.append((topic, n))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-oracle", action="store_true")
    ap.add_argument("--wait", type=float, default=5.0, help="wall s for discovery")
    a = ap.parse_args(argv)
    import rclpy
    rclpy.init()
    node = rclpy.create_node("ground_truth_guard")
    try:
        end = time.monotonic() + a.wait
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
        subs = {}
        for t in GT_TOPICS + ORACLE_TOPICS:
            subs[t] = sorted({"%s/%s" % (i.node_namespace.rstrip("/"), i.node_name)
                              for i in node.get_subscriptions_info_by_topic(t)})
    except Exception as exc:                            # noqa: BLE001
        print("GROUND_TRUTH_GUARD ERROR could not read the graph: %s" % exc)
        return 2
    finally:
        node.destroy_node()
        rclpy.shutdown()
    for t, nodes in subs.items():
        if nodes:
            print("GROUND_TRUTH_GUARD %s <- %s" % (t, ", ".join(nodes)))
    bad = violations(subs, a.allow_oracle)
    for t, n in bad:
        print("GROUND_TRUTH_GUARD VIOLATION runtime node %s subscribes to %s" % (n, t))
    print("GROUND_TRUTH_GUARD %s" % ("FAIL" if bad else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
