#!/usr/bin/env python3
"""Actuator lag and backlash between the command arbiter and the controller
(readiness T4.3).

    ros2 run ua_ibvs_sim actuator_lag        (pick_place actuator_errors:=true)

The arbiter publishes on `input_topic`; this republishes on the controller's
`output_topic` at `rate_hz` (sim time), each joint passed through a first-order
lag and a backlash (injected_errors.Actuator), both drawn per joint from the
episode seed. The last command is held between messages, as the velocity
controller itself would hold it, so the lag keeps evolving at the fixed rate.
"""
import os

import numpy as np
import rclpy
import rclpy.executors
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from ua_ibvs_sim import injected_errors as IE


class ActuatorLag(Node):
    def __init__(self):
        super().__init__("actuator_lag")
        pkg = get_package_share_directory("ua_ibvs_sim")
        d = self.declare_parameter
        d("config", os.path.join(pkg, "config", "injected_errors.yaml"))
        d("seed", 0)
        d("input_topic", "/arm_velocity_controller/commands_raw")
        d("output_topic", "/arm_velocity_controller/commands")
        p = lambda n: self.get_parameter(n).value
        self.cfg = yaml.safe_load(open(p("config")))["actuator"]
        self.seed = int(p("seed"))
        self.act = None
        self.cmd = None
        self.t_last = None
        self.out = self.create_publisher(Float64MultiArray, p("output_topic"), 1)
        self.create_subscription(Float64MultiArray, p("input_topic"), self._on_cmd, 10)
        self.create_timer(1.0 / float(self.cfg["rate_hz"]), self._tick)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd(self, m):
        self.cmd = np.asarray(m.data, float)
        if self.act is None:
            tau, b = IE.draw_actuator(self.seed, len(self.cmd), self.cfg["lag_tau_s"],
                                      self.cfg["backlash_rad"])
            self.act = IE.Actuator(tau, b)
            self.get_logger().info("actuator_lag: seed %d, lag tau %s s, backlash %s rad"
                                   % (self.seed, np.round(tau, 4).tolist(),
                                      np.round(b, 5).tolist()))

    def _tick(self):
        if self.act is None:
            return
        now = self._now()
        dt = 1.0 / float(self.cfg["rate_hz"]) if self.t_last is None else now - self.t_last
        self.t_last = now
        if dt <= 0.0:
            return
        self.out.publish(Float64MultiArray(data=self.act.step(self.cmd, dt).tolist()))


def main():
    rclpy.init()
    node = ActuatorLag()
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
