#!/usr/bin/env python3
"""Gate 1: does the wrist hold still for 30 s of SIM time with the new inertia?

MEASURED IN SIM TIME, NOT WALL CLOCK. This world runs well below real time, so
a wall-clock window would report the machine rather than the controller
(the development notes). The window closes on /clock.

Reports, per joint: drift from the pose held at t0, peak-to-peak excursion, and
- for wrist_rot specifically, which is the joint the halved camera hangs off -
the dominant oscillation frequency from a zero-crossing count.
"""
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

WINDOW_S = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
SETTLE_S = 5.0


class Hold(Node):
    def __init__(self):
        super().__init__("gate1_hold")
        self.set_parameters([rclpy.parameter.Parameter(
            "use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.t, self.q, self.names = [], [], None
        self.create_subscription(JointState, "/joint_states", self.cb, 50)

    def cb(self, m):
        if self.names is None:
            self.names = list(m.name)
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        self.t.append(t)
        self.q.append([m.position[m.name.index(n)] for n in self.names])


def main():
    rclpy.init()
    n = Hold()
    print("waiting for /joint_states ...", flush=True)
    while rclpy.ok() and not n.t:
        rclpy.spin_once(n, timeout_sec=1.0)
    t0 = n.t[0]
    print("first sim stamp %.3f; settling %.0f s then measuring %.0f s (SIM)"
          % (t0, SETTLE_S, WINDOW_S), flush=True)
    while rclpy.ok() and (n.t[-1] - t0) < (SETTLE_S + WINDOW_S):
        rclpy.spin_once(n, timeout_sec=1.0)

    t = np.array(n.t)
    q = np.array(n.q)
    m = t >= (t0 + SETTLE_S)
    t, q = t[m], q[m]
    print("\nsamples %d over sim %.2f s (%.1f Hz in SIM time)"
          % (len(t), t[-1] - t[0], len(t) / max(t[-1] - t[0], 1e-9)))
    print("\n%-16s %12s %12s %12s %10s" %
          ("joint", "drift(rad)", "p2p(rad)", "std(rad)", "p2p(deg)"))
    worst = 0.0
    for i, name in enumerate(n.names):
        x = q[:, i]
        drift = x[-1] - x[0]
        p2p = x.max() - x.min()
        print("%-16s %12.6f %12.6f %12.6f %10.4f"
              % (name, drift, p2p, x.std(), np.degrees(p2p)))
        if "finger" not in name and "gripper" not in name:
            worst = max(worst, p2p)

    if "wrist_rot" in n.names:
        x = q[:, n.names.index("wrist_rot")]
        xc = x - x.mean()
        crossings = int(np.sum(np.diff(np.signbit(xc)) != 0))
        dur = t[-1] - t[0]
        print("\nwrist_rot: %d zero-crossings in %.1f s of SIM time"
              % (crossings, dur))
        if crossings >= 4:
            print("           dominant freq ~ %.2f Hz (SIM), amplitude "
                  "%.6f rad" % (crossings / (2.0 * dur), xc.std()))
        else:
            print("           no sustained oscillation "
                  "(fewer than 4 crossings)")

    TOL = 1e-3
    print("\nGATE 1 hold: worst arm-joint p2p = %.6f rad (%.4f deg) "
          "against tol %.6f rad -> %s"
          % (worst, np.degrees(worst), TOL, "PASS" if worst <= TOL else "FAIL"))
    n.destroy_node()
    rclpy.shutdown()
    return 0 if worst <= TOL else 1


if __name__ == "__main__":
    sys.exit(main())
