#!/usr/bin/env python3
"""Deliver camera topics late, jittered and with drops (readiness T4.3).

    ros2 run ua_ibvs_sim image_delay_relay        (pick_place image_latency:=true)

Each `inputs[i]` is republished on `outputs[i]` after the frame's delay, never
reordered; a dropped frame is not republished. The delay and the drop are
functions of (seed, acquisition stamp) (injected_errors.frame_fate), so the
colour and depth images of one frame share them -- the detector pairs the two by
stamp. Stamps are NOT changed: the data simply arrives older, which is what the
input guards and the watchdog measure. Sim time throughout.
"""
import os

import rclpy
import rclpy.executors
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from ua_ibvs_sim import injected_errors as IE

SENSOR_QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


class ImageDelayRelay(Node):
    def __init__(self):
        super().__init__("image_delay_relay")
        pkg = get_package_share_directory("ua_ibvs_sim")
        d = self.declare_parameter
        d("config", os.path.join(pkg, "config", "injected_errors.yaml"))
        d("seed", 0)
        d("inputs", ["/gemini305/color/image_raw", "/gemini305/depth/image_perturbed"])
        d("outputs", ["/gemini305/color/image_delayed", "/gemini305/depth/image_delayed"])
        p = lambda n: self.get_parameter(n).value
        c = yaml.safe_load(open(p("config")))["image"]
        self.seed = int(p("seed"))
        self.lat = (float(c["latency_min_s"]), float(c["latency_max_s"]))
        self.drop = float(c["drop_prob"])
        self.n_in = self.n_drop = 0
        self.queues = []
        for src, dst in zip(p("inputs"), p("outputs")):
            pub = self.create_publisher(Image, dst, SENSOR_QOS)
            q = IE.InOrderQueue()
            self.queues.append((q, pub))
            self.create_subscription(Image, src, lambda m, q=q: self._on(m, q), SENSOR_QOS)
        self.create_timer(0.005, self._flush)
        self.create_timer(10.0, self._report)
        self.get_logger().info("image_delay_relay: %s -> %s, delay U[%.3f, %.3f] s, drop %.3f, "
                               "seed %d" % (p("inputs"), p("outputs"), self.lat[0], self.lat[1],
                                            self.drop, self.seed))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on(self, m, q):
        self.n_in += 1
        stamp_ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        dropped, delay = IE.frame_fate(self.seed, stamp_ns, self.lat[0], self.lat[1], self.drop)
        if dropped:
            self.n_drop += 1
            return
        q.push(self._now(), delay, m)

    def _flush(self):
        now = self._now()
        for q, pub in self.queues:
            for m in q.pop_due(now):
                pub.publish(m)

    def _report(self):
        self.get_logger().info("image_delay_relay: %d messages in, %d dropped (%.1f %%)"
                               % (self.n_in, self.n_drop,
                                  100.0 * self.n_drop / max(self.n_in, 1)))


def main():
    rclpy.init()
    node = ImageDelayRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
