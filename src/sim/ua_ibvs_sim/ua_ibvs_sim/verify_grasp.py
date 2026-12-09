"""Acceptance check: the fruit must not move relative to the jaw while held.

WHAT IT ASSERTS. While `/grasp/state` reports a held fruit, the jaw->fruit
offset must stay within `tol_m` of its value at attach. That is the difference
between a weld and friction, and it is the only test that tells them apart from
outside the simulator: friction carries a fruit perfectly well through a slow
transfer and lets it slide the moment the arm accelerates, so a test that only
checks "did the fruit arrive" passes a rig that is one fast move away from
dropping everything.

WHY DRIFT AND NOT CONTACT. Contact is a symptom, not the state. The weld is a
joint; if it exists the offset is constant to numerical noise, and if it does
not the offset moves. MEASURED on gz-sim 6.18.0: a welded body held 20 N for
4 s at 0.0 m displacement, bit-identical pose. So a tolerance of a few mm is
enormous headroom against a real weld and still catches friction immediately.

FAILS LOUDLY AND WITH NUMBERS. Every verdict prints the measured drift and the
threshold it was compared against, per this workspace's logging convention --
never a bare "grasp lost".

Run standalone against a live pick-and-place:
    ros2 run ua_ibvs_sim verify_grasp
Exit 0 = every held interval stayed inside tolerance (or nothing was held,
which is reported as INCONCLUSIVE, not as a pass).
"""
import re
import sys

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

_STATE = re.compile(
    r"holding=(?P<held>\S+)\s+drift_m=(?P<drift>[-\d.eE]+)\s+"
    r"peak_m=(?P<peak>[-\d.eE]+)\s+tol_m=(?P<tol>[-\d.eE]+)\s+"
    r"enabled=(?P<en>\S+)")


class VerifyGrasp(Node):
    def __init__(self):
        super().__init__("verify_grasp")
        d = self.declare_parameter
        d("tol_m", 0.003)
        d("timeout_s", 600.0)
        #: Samples inside tolerance needed before a held interval counts as
        #: evidence. One sample proves nothing: the weld forms at the pose the
        #: fruit already had, so the first reading is trivially zero drift.
        d("min_samples", 20)
        self.tol = float(self.get_parameter("tol_m").value)
        self.min_n = int(self.get_parameter("min_samples").value)

        self.samples = 0
        self.worst = 0.0
        self.worst_fruit = ""
        self.violations = []
        self.held_seen = set()
        self.enabled = None
        self.create_subscription(String, "/grasp/state", self._state, 10)
        self.create_subscription(Float64, "/grasp/drift_m", self._drift, 10)
        self._held = None

    def _drift(self, msg):
        pass          # state carries drift too; kept so the topic is exercised

    def _state(self, msg):
        m = _STATE.search(msg.data)
        if not m:
            return
        held = m.group("held")
        drift = float(m.group("drift"))
        self.enabled = m.group("en") == "True"
        if held == "none":
            self._held = None
            return
        self._held = held
        self.held_seen.add(held)
        self.samples += 1
        if drift > self.worst:
            self.worst, self.worst_fruit = drift, held
        if drift > self.tol:
            self.violations.append((held, drift))
            self.get_logger().error(
                "grasp drift VIOLATION: %s moved %.5f m relative to the jaw "
                "> tol %.5f m while the grasp flag was set" % (held, drift, self.tol))

    def verdict(self):
        if self.enabled is False:
            print("INCONCLUSIVE: rigid_carry:=false, so no weld was expected. "
                  "Nothing asserted.")
            return 0
        if not self.held_seen:
            print("INCONCLUSIVE: no fruit was ever reported held, so the weld "
                  "was never exercised. This is NOT a pass.")
            return 2
        if self.samples < self.min_n:
            print("INCONCLUSIVE: only %d held samples < min_samples %d; the "
                  "weld was not observed long enough to judge."
                  % (self.samples, self.min_n))
            return 2
        if self.violations:
            print("FAIL: %d of %d held samples exceeded tolerance. Worst: %s "
                  "drifted %.5f m > tol %.5f m. Fruit held: %s"
                  % (len(self.violations), self.samples, self.worst_fruit,
                     self.worst, self.tol, ", ".join(sorted(self.held_seen))))
            return 1
        print("PASS: %d held samples, worst drift %.5f m <= tol %.5f m "
              "(fruit: %s). The fruit-to-gripper transform held."
              % (self.samples, self.worst, self.tol,
                 ", ".join(sorted(self.held_seen))))
        return 0


def main():
    rclpy.init()
    n = VerifyGrasp()
    end = n.get_clock().now().nanoseconds + \
        float(n.get_parameter("timeout_s").value) * 1e9
    try:
        while rclpy.ok() and n.get_clock().now().nanoseconds < end:
            rclpy.spin_once(n, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    rc = n.verdict()
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(rc)
