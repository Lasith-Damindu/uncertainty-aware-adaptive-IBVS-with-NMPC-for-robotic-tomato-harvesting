#!/usr/bin/env python3
"""Exactly one source commands the arm at a time (readiness plan T1.4).

    ros2 run visual_servo_control arm_cmd_arbiter

THE DEFECT. home_pose, the servo law and the sequencer all published on
/arm_velocity_controller/commands and were kept apart only by enable flags and
by home_pose falling silent (defect #5). Nothing stopped two of them landing on
the controller in the same period, and nothing recorded who was driving.

THE RULE: EXPLICIT OWNERSHIP, NAMED BY THE ORCHESTRATOR.
Each source publishes on /arm_cmd/<source>. The sequencer, which already
decides who drives (it enables the servo, it runs the open-loop legs), names
the owner on /arm_cmd/select; home_pose owns at startup. Only the owner's
commands are forwarded; every other message is dropped and counted, and the
drops are logged with the source and the owner they lost to.

A lease ("the last publisher wins after X s of silence") was rejected: the
servo publishes as slowly as 2 Hz here, so any lease has to exceed 0.5 s, and
during that handover the sequencer's open-loop legs would integrate their
reference while their commands were dropped and then send one large step.

ON EVERY SWITCH the arbiter sends one ZERO command. The velocity controller
holds the last command it received, so without it the old owner's last
velocity would keep driving the arm until the new owner's first message.

THE WATCHDOG (readiness T2.3). While the camera images or /joint_states are
older than the input-age limit (search_data_max_age_s, 0.6 s, active_search.yaml
-- the servo's own limit), EVERY source's command is dropped and zero is sent,
on the transition and then every watchdog period, because the velocity
controller would otherwise keep the last command. Ages are in sim time, from
the messages' own header stamps. Commands resume when both are fresh again.
watchdog:=false turns it off. It guards every path only behind this arbiter
(cmd_arbiter:=true); the servo keeps its own input guard either way.
"""
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String

from visual_servo_control.active_perception import defaults as _search_defaults

SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class ArbiterCore:
    """The policy, without ROS: what to forward, what to drop, when to zero."""

    def __init__(self, sources, owner):
        if owner not in sources:
            raise ValueError("initial owner %r is not one of the sources %s" % (owner, sources))
        self.sources = tuple(sources)
        self.owner = owner
        self.width = None                    # joint count, from the first command
        self.dropped = {s: 0 for s in self.sources}
        # watchdog (T2.3): input -> last header stamp (sim s); None = disabled
        self.max_age = None
        self.stamps = {}
        self.stale_drops = 0

    def watch(self, inputs, max_age):
        """Enable the watchdog over `inputs` (names), each needing an age <= max_age."""
        self.max_age = float(max_age)
        self.stamps = {n: None for n in inputs}

    def seen(self, name, stamp):
        if name in self.stamps:
            self.stamps[name] = max(stamp, self.stamps[name] or stamp)

    def stale(self, now):
        """{input: age or None (never seen)} for every input past the limit."""
        if self.max_age is None:
            return {}
        # A stamp slightly AHEAD of this node's clock is clock skew, not a stale
        # input: /joint_states is stamped by the controller manager, a step
        # ahead of /clock here. MEASURED 2026-10-29: age -0.008 s tripped the
        # first version and zeroed every command. Only an age beyond the limit
        # either way counts.
        return {n: (None if t is None else now - t) for n, t in self.stamps.items()
                if t is None or abs(now - t) > self.max_age}

    def zero(self):
        return [0.0] * self.width if self.width else None

    def command(self, source, data, now=None):
        """('forward', data), ('drop', reason) or ('stale', reason) for one command."""
        if source not in self.sources:
            return "drop", "unknown source %r" % source
        self.width = len(data)
        if source != self.owner:
            self.dropped[source] += 1
            return "drop", "%s is not the owner (%s); dropped %d so far" % (
                source, self.owner, self.dropped[source])
        if now is not None:
            stale = self.stale(now)
            if stale:
                self.stale_drops += 1
                return "stale", "inputs stale %s > max_age %.2f s; %s dropped, zero held" % (
                    {k: ("never" if v is None else round(v, 3)) for k, v in stale.items()},
                    self.max_age, source)
        return "forward", list(data)

    def select(self, source):
        """(changed, zero_or_None, detail) for a request to hand over to `source`."""
        if source not in self.sources:
            return False, None, "refused: %r is not one of %s; owner stays %s" % (
                source, self.sources, self.owner)
        if source == self.owner:
            return False, None, "%s already owns the arm" % source
        prev, self.owner = self.owner, source
        zero = [0.0] * self.width if self.width else None
        return True, zero, "owner %s -> %s%s" % (
            prev, source, "" if zero else " (no command seen yet, no zero sent)")


class ArmCmdArbiter(Node):
    def __init__(self):
        super().__init__("arm_cmd_arbiter")
        d = self.declare_parameter
        d("output_topic", "/arm_velocity_controller/commands")
        d("sources", ["home_pose", "servo", "sequencer", "residual"])
        d("initial_owner", "home_pose")
        d("input_prefix", "/arm_cmd/")
        d("select_topic", "/arm_cmd/select")
        d("watchdog", True)
        d("image_topic", "/gemini305/color/image_raw")
        d("joint_states_topic", "/joint_states")
        d("input_max_age_s", float(_search_defaults()["search_data_max_age_s"]))
        d("watchdog_period_s", 0.1)
        p = lambda n: self.get_parameter(n).value
        self.core = ArbiterCore(list(p("sources")), p("initial_owner"))
        self.watchdog = bool(p("watchdog"))
        self._was_stale = False
        if self.watchdog:
            self.core.watch(("image", "joint_states"), p("input_max_age_s"))
            self.create_subscription(Image, p("image_topic"),
                                     lambda m: self._seen("image", m), SENSOR_QOS)
            self.create_subscription(JointState, p("joint_states_topic"),
                                     lambda m: self._seen("joint_states", m), 10)
            self.create_timer(float(p("watchdog_period_s")), self._on_watchdog)
        self.out = self.create_publisher(Float64MultiArray, p("output_topic"), 1)
        self.pub_active = self.create_publisher(String, "~/active", LATCHED)
        for s in self.core.sources:
            self.create_subscription(Float64MultiArray, p("input_prefix") + s,
                                     lambda m, s=s: self._on_cmd(s, m), 1)
        self.create_subscription(String, p("select_topic"), self._on_select, LATCHED)
        self._announce("initial")
        self.get_logger().info("arm_cmd_arbiter: %s -> %s, sources %s, owner %s"
                               % (p("input_prefix") + "<source>", p("output_topic"),
                                  list(self.core.sources), self.core.owner))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _announce(self, why):
        self.pub_active.publish(String(data="%s|%.3f|%s" % (self.core.owner, self._now(), why)))

    def _seen(self, name, m):
        self.core.seen(name, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)

    def _on_watchdog(self):
        """Hold zero while inputs are stale; log each transition once."""
        stale = self.core.stale(self._now())
        if stale:
            zero = self.core.zero()
            if zero is not None:
                self.out.publish(Float64MultiArray(data=zero))
            if not self._was_stale:
                self.get_logger().error(
                    "arm_cmd_arbiter: WATCHDOG -- inputs stale %s > input_max_age_s %.2f s; "
                    "all commands zeroed" % ({k: ("never" if v is None else round(v, 3))
                                              for k, v in stale.items()}, self.core.max_age))
                self._announce("watchdog: stale %s" % sorted(stale))
        elif self._was_stale:
            self.get_logger().info("arm_cmd_arbiter: WATCHDOG -- inputs fresh again; "
                                   "%d commands were dropped while stale" % self.core.stale_drops)
            self._announce("watchdog: fresh")
        self._was_stale = bool(stale)

    def _on_cmd(self, source, m):
        verdict, info = self.core.command(source, m.data,
                                          self._now() if self.watchdog else None)
        if verdict == "forward":
            self.out.publish(Float64MultiArray(data=info))
        elif verdict == "stale":
            zero = self.core.zero()
            if zero is not None:
                self.out.publish(Float64MultiArray(data=zero))
            self.get_logger().warn("arm_cmd_arbiter: %s" % info, throttle_duration_sec=2.0)
        elif self.core.dropped.get(source, 0) == 1:
            self.get_logger().warn("arm_cmd_arbiter: %s" % info)
        else:
            self.get_logger().warn("arm_cmd_arbiter: %s" % info, throttle_duration_sec=5.0)

    def _on_select(self, m):
        changed, zero, detail = self.core.select(m.data.strip())
        if changed:
            if zero is not None:
                self.out.publish(Float64MultiArray(data=zero))
            self._announce(detail)
            self.get_logger().info("arm_cmd_arbiter: %s" % detail)
        elif detail.startswith("refused"):
            self.get_logger().error("arm_cmd_arbiter: %s" % detail)


def main():
    rclpy.init()
    node = ArmCmdArbiter()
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
