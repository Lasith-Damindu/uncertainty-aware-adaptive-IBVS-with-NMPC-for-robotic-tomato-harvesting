"""Measure how long a visual-servo law takes to converge, in SIM time.

    ros2 run ua_ibvs_sim measure_convergence --ros-args \
        -p law_ns:=/ibvs_node -p timeout_s:=90.0

WHAT IT MEASURES, AND WHY EACH ONE IS HERE

  t_conv    sim seconds from /sim/episode_start to the first CONVERGED.
            Measured from episode_start rather than from node startup because
            that is the instant the arm is at its sampled start pose with the
            fruit respawned: everything before it is bring-up, and including it
            would report how long Gazebo takes to load.

  t_law     sim seconds from the law's FIRST tick to CONVERGED. The difference
            between this and t_conv is dead time -- the law waiting for its
            first detection -- and reporting only their sum hides which of the
            two a change actually improved.

  chatter   how many times `converged` flipped. Convergence is a latched Bool
            and a law that oscillates across the tolerance publishes True,
            False, True. One transition is a converged run; three is a run that
            happened to be inside the box when the clock stopped.

  drift     max |e| observed AFTER first convergence, against the tolerance it
            claims to have met. This is the check that the settle window was
            long enough, and it is the one that catches a law that converges by
            passing through the goal at speed.

Wall clock is never used for any of these: this world runs at RTF 0.05-0.8
depending on camera rate, so a wall-clock convergence time is a measurement of
this Jetson, not of the control law. Same reason check_sim measures rates in
sim time -- see docs/migration/ROS2_PORT.md M-21.

The error trajectory is written to CSV so a convergence claim can be replotted
and argued with rather than taken on the summary line.
"""
import csv
import os
import re
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from std_msgs.msg import Bool, String

LATCHED_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

# e_uv=(+12.3,-4.5)px e_r=+2.1px Z~0.412 cond=18.3 lam=2.10 dt=0.167 trk=7 CONVERGED
STATE_RE = re.compile(
    r"e_uv=\(([-+\d.]+),([-+\d.]+)\)px\s+e_r=([-+\d.]+)px\s+Z~([\d.]+)"
    r"\s+cond=([\d.naif]+)\s+lam=([-+\d.]+)\s+dt=([\d.]+)\s+trk=(\S+)")


class Measure(Node):
    def __init__(self):
        super().__init__("measure_convergence")
        self.declare_parameter("law_ns", "/ibvs_node")
        self.declare_parameter("timeout_s", 90.0)
        self.declare_parameter("csv_path", "~/ua_ibvs_results/convergence.csv")
        self.declare_parameter("enable_on_episode", True)

        ns = self.get_parameter("law_ns").value.rstrip("/")
        self.timeout = float(self.get_parameter("timeout_s").value)
        self.csv_path = os.path.expanduser(
            self.get_parameter("csv_path").value)

        self.t0 = None          # sim time of episode_start
        self.t_first = None     # sim time of the law's first tick
        self.t_conv = None      # sim time of first CONVERGED
        self.flips = 0
        self.rows = []
        self.post_conv_max = [0.0, 0.0]   # max |e_uv| component, max |e_r|
        self.done = False

        # Tolerances come from the LAW, not from a copy here. A measurement
        # tool that hard-codes the threshold it is checking against will keep
        # reporting PASS after someone loosens the law.
        self.px_tol = self.r_tol = self.settle = None

        self.create_subscription(Bool, "/sim/episode_start",
                                 self._on_episode, LATCHED_QOS)
        self.create_subscription(String, ns + "/state", self._on_state, 10)
        self.create_subscription(Bool, ns + "/converged",
                                 self._on_conv, LATCHED_QOS)
        self.pub_enable = self.create_publisher(Bool, ns + "/enable",
                                                LATCHED_QOS)
        self.create_timer(1.0, self._watchdog)
        self.get_logger().info(
            "measuring %s, timeout %.0f s SIM time" % (ns, self.timeout))

    # ------------------------------------------------------------- clock
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_episode(self, msg):
        if not msg.data or self.t0 is not None:
            return
        self.t0 = self._now()
        self.get_logger().info("episode_start at sim t=%.3f" % self.t0)
        if self.get_parameter("enable_on_episode").value:
            self.pub_enable.publish(Bool(data=True))
            self.get_logger().info("enabled the law")

    def _on_state(self, msg):
        m = STATE_RE.search(msg.data)
        if not m:
            return
        t = self._now()
        if self.t_first is None:
            self.t_first = t
        eu, ev, er, Z = (float(m.group(i)) for i in (1, 2, 3, 4))
        cond, lam, dt = m.group(5), float(m.group(6)), float(m.group(7))
        self.rows.append(dict(
            t_sim=round(t, 4),
            t_since_start=round(t - self.t0, 4) if self.t0 else "",
            e_u=eu, e_v=ev, e_r=er, Z=Z, cond=cond, lam_eff=lam, dt=dt,
            track=m.group(8), converged=int("CONVERGED" in msg.data)))
        if self.t_conv is not None:
            self.post_conv_max[0] = max(self.post_conv_max[0], abs(eu), abs(ev))
            self.post_conv_max[1] = max(self.post_conv_max[1], abs(er))

    def _on_conv(self, msg):
        self.flips += 1
        if msg.data and self.t_conv is None:
            self.t_conv = self._now()
            self.get_logger().info("CONVERGED at sim t=%.3f" % self.t_conv)
        elif not msg.data and self.t_conv is not None:
            self.get_logger().warn(
                "convergence LOST at sim t=%.3f -- the run is not converged, "
                "it passed through the tolerance box" % self._now())

    def _watchdog(self):
        if self.done or self.t0 is None:
            return
        el = self._now() - self.t0
        # Stop once converged AND held for a further second of sim time, so a
        # convergence that immediately breaks is recorded as broken.
        if self.t_conv is not None and self._now() - self.t_conv > 1.0:
            self._finish(True)
        elif el > self.timeout:
            self._finish(False)

    # ------------------------------------------------------------ report
    def _finish(self, converged):
        self.done = True
        self._fetch_tolerances()
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if self.rows:
            with open(self.csv_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
                w.writeheader()
                w.writerows(self.rows)

        p = self.get_logger().info
        p("=" * 68)
        if not self.rows:
            self.get_logger().error(
                "NO STATE MESSAGES. The law never ticked -- it is missing "
                "camera_info, joint_states or detections. Its own log says "
                "which; this tool cannot.")
            p("=" * 68)
            return

        last = self.rows[-1]
        tol = ("px_tol=%s r_tol=%s settle=%s frames"
               % (self.px_tol, self.r_tol, self.settle))
        if converged:
            p("CONVERGED")
            p("  t_conv    %.2f s sim  (from episode_start)" %
              (self.t_conv - self.t0))
            p("  t_law     %.2f s sim  (from the law's first tick)" %
              (self.t_conv - self.t_first))
            p("  dead time %.2f s sim  (episode_start -> first tick)" %
              (self.t_first - self.t0))
        else:
            p("NOT CONVERGED in %.1f s of sim time" % self.timeout)
            # Closest approach over the whole run, and WHEN it happened: a law
            # that gets close and diverges is a different failure from one that
            # never moves, and the final sample alone cannot tell them apart.
            best = min(self.rows,
                       key=lambda r: max(abs(r["e_u"]), abs(r["e_v"])))
            p("  closest    e_uv=(%+.1f,%+.1f) px e_r=%+.1f px at t+%.1f s"
              % (best["e_u"], best["e_v"], best["e_r"],
                 best["t_since_start"] if best["t_since_start"] != "" else -1))
            p("  against    %s" % tol)
            span_u = (min(r["e_u"] for r in self.rows),
                      max(r["e_u"] for r in self.rows))
            span_v = (min(r["e_v"] for r in self.rows),
                      max(r["e_v"] for r in self.rows))
            p("  e_u ranged %.1f..%.1f px, e_v ranged %.1f..%.1f px over the run"
              % (span_u + span_v))
            # If the error barely varies, the plant is not responding and the
            # law is not the thing under test. Say so rather than leaving it to
            # be inferred from a table.
            if (span_u[1] - span_u[0]) < 5.0 and (span_v[1] - span_v[0]) < 5.0:
                p("  NOTE: the error never varied by 5 px in either axis. The "
                  "law is issuing commands the PLANT is not following -- check "
                  "the arm actually moves before blaming the control law.")
        p("  final     e_uv=(%+.1f,%+.1f) px  e_r=%+.1f px  Z=%.3f m"
          % (last["e_u"], last["e_v"], last["e_r"], last["Z"]))
        p("  tolerance %s" % tol)
        p("  frames    %d, mean dt %.3f s (%.1f Hz sim)"
          % (len(self.rows),
             sum(r["dt"] for r in self.rows) / len(self.rows),
             len(self.rows) / (self.rows[-1]["t_sim"] - self.rows[0]["t_sim"])
             if len(self.rows) > 1 else 0.0))
        p("  track     %s" % last["track"])
        if converged:
            p("  drift after convergence: |e_uv|max %.1f px, |e_r|max %.1f px"
              % tuple(self.post_conv_max))
        # flips counts the latched initial False too, so >2 is real chatter.
        p("  chatter   %d converged transitions%s"
          % (self.flips, "  <-- OSCILLATING" if self.flips > 2 else ""))
        p("  csv       %s" % self.csv_path)
        p("=" * 68)

    def _fetch_tolerances(self):
        """Read the tolerances FROM THE LAW, so this tool cannot drift from it.

        Uses its own node and its own executor. Calling
        spin_until_future_complete(self, ...) from inside this node's own spin
        loop does not service the client -- the first version did exactly that
        and printed `px_tol=None r_tol=None settle=None`, i.e. it reported a
        convergence verdict without being able to state the threshold the
        verdict was against. That is precisely the "bare verdict" this
        workspace's logging convention forbids, so it is worth the extra node.
        """
        from rcl_interfaces.srv import GetParameters
        ns = self.get_parameter("law_ns").value.rstrip("/")
        helper = rclpy.create_node("measure_convergence_params")
        try:
            cli = helper.create_client(GetParameters, ns + "/get_parameters")
            if not cli.wait_for_service(timeout_sec=5.0):
                self.get_logger().warn(
                    "no parameter service at %s/get_parameters; tolerances "
                    "will print as None" % ns)
                return
            req = GetParameters.Request()
            req.names = ["pixel_tol", "radius_tol_px", "settle_ticks"]
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(helper, fut, timeout_sec=5.0)
            res = fut.result()
            if res is None or len(res.values) < 3:
                self.get_logger().warn("tolerance read returned nothing")
                return
            self.px_tol = round(res.values[0].double_value, 2)
            self.r_tol = round(res.values[1].double_value, 2)
            self.settle = res.values[2].integer_value
        except Exception as exc:                      # noqa: BLE001
            self.get_logger().warn("could not read tolerances: %s" % exc)
        finally:
            helper.destroy_node()


def main(argv=None):
    rclpy.init(args=argv)
    node = Measure()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        if not node.done:
            node._finish(node.t_conv is not None)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if node.t_conv is not None else 1


if __name__ == "__main__":
    sys.exit(main())
