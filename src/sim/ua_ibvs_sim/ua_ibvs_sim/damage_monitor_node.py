#!/usr/bin/env python3
"""Virtual damage sensor for every fruit the pads touch (decision FL-2).

WHY A VIRTUAL SENSOR. Fortress/DART simulates the fruit as a rigid body with
rigid contact: kp/kd/min_depth are inert (the development notes) and no deformable body
exists. So nothing in the simulator can bruise. This node turns the MEASURED
pad force into contact radius, area and pressure with Hertz theory on the
fruit's declared geometry and stiffness (fruit_model.hertz_pad_contact), and
fires BRUISED / CRUSHED against that fruit's derived thresholds.

INPUTS
  /tactile_node/pad_force   [F_left, F_right], N -- finger-joint |effort|,
                            the verified grip-force source (MATH_SPEC 53'').
  /gripper/<pad>/contacts   WHICH body each pad touches. Fortress contact
                            messages carry no force (D-39); they are used only
                            to attribute a pad's force to a named fruit.
  /fruit/specs              latched JSON list of fruit_model.FruitSpec dicts,
                            published by whoever spawned the fruit.
  /robot_description        latched URDF; the pad width is DERIVED from it.
OUTPUTS
  ~/events   std_msgs/String JSON, one per BRUISED / CRUSHED event
  ~/state    std_msgs/String JSON, per-fruit per-finger peaks, at state_rate_hz
  <log_dir>/damage_peaks.csv, damage_events.csv on shutdown (if log_dir set)

A pad force with NO fruit in contact is not attributed to anything: finger
damping and joint friction make |effort| nonzero while the jaw moves in air
(measured 0.37 N peak in the baseline run with no contact at all).
"""
import csv
import json
import os
from types import SimpleNamespace

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from std_msgs.msg import Float64MultiArray, String
from visual_servo_core import node_runtime as RT

from ua_ibvs_sim import fruit_model as M

try:
    from ros_gz_interfaces.msg import Contacts
except ImportError:                                      # pragma: no cover
    Contacts = None

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
SENSOR = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                    history=HistoryPolicy.KEEP_LAST)
PADS = ("left", "right")


def fruit_from_collision(scoped, prefix):
    """'fruit_03::fruit::collision' -> 'fruit_03', or None if not a fruit."""
    for part in (scoped or "").split("::"):
        if part.startswith(prefix):
            return part
    return None


class DamageMonitor(Node):
    def __init__(self):
        super().__init__("damage_monitor")
        d = self.declare_parameter
        d("fruit_prefix", "fruit_")
        d("pad_width_m", 0.0)       # 0 = derive from /robot_description
        d("pad_E_MPa", 0.0)         # 0 = rigid pad (conservative)
        # A pad keeps its fruit this long after the last contact message, so
        # sensor jitter does not drop a force sample on the floor.
        d("contact_hold_s", 0.05)
        d("state_rate_hz", 5.0)
        d("log_dir", "")
        p = lambda n: self.get_parameter(n).value      # noqa: E731
        self.prefix = p("fruit_prefix")
        self.pad_w = float(p("pad_width_m")) or None
        self.pad_E = float(p("pad_E_MPa")) * 1e6 or None
        self.hold = float(p("contact_hold_s"))
        self.log_dir = p("log_dir")

        self.models = {}            # fruit name -> DamageModel
        self.specs = {}
        self.touch = {k: (None, -1e9) for k in PADS}   # pad -> (fruit, t)

        self.pub_ev = self.create_publisher(String, "~/events", 50)
        self.pub_st = self.create_publisher(String, "~/state", 5)
        self.create_subscription(String, "/fruit/specs", self._on_specs, LATCHED)
        self.create_subscription(String, "/robot_description", self._on_urdf, LATCHED)
        self.create_subscription(Float64MultiArray, "/tactile_node/pad_force",
                                 self._on_force, 50)
        if Contacts is not None:
            for k in PADS:
                self.create_subscription(Contacts, "/gripper/%s/contacts" % k,
                                         (lambda m, k=k: self._on_contacts(k, m)), SENSOR)
        else:
            self.get_logger().error("ros_gz_interfaces missing: no contact "
                                    "attribution, NO DAMAGE WILL BE DETECTED")
        self.create_timer(1.0 / float(p("state_rate_hz")), self._publish_state)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ----------------------------------------------------------- inputs
    def _on_urdf(self, msg):
        if self.pad_w is not None:
            return
        try:
            self.pad_w = M.pad_width_from_urdf(msg.data)
            self.get_logger().info("pad width %.4f m, derived from /robot_description"
                                   % self.pad_w)
        except Exception as e:                           # pragma: no cover
            self.get_logger().error("could not derive pad width from URDF: %s" % e)

    def _on_specs(self, msg):
        for d in json.loads(msg.data):
            spec = SimpleNamespace(**d)
            self.specs[spec.name] = spec
        self.get_logger().info("fruit specs: %d known" % len(self.specs))

    def _on_contacts(self, pad, msg):
        for c in msg.contacts:
            for ent in (c.collision1, c.collision2):
                name = fruit_from_collision(ent.name, self.prefix)
                if name:
                    self.touch[pad] = (name, self._now())
                    return

    def _model(self, name):
        if name not in self.models:
            spec = self.specs.get(name)
            if spec is None or self.pad_w is None:
                return None
            self.models[name] = M.DamageModel(spec, self.pad_w, self.pad_E)
        return self.models[name]

    def _on_force(self, msg):
        t = self._now()
        for pad, F in zip(PADS, msg.data):
            name, tc = self.touch[pad]
            if name is None or t - tc > self.hold:
                continue
            dm = self._model(name)
            if dm is None:
                self.get_logger().warn(
                    "%s pad touches %s at %.2f N but it has no spec%s; not scored"
                    % (pad, name, F, "" if self.pad_w else " and pad width is unknown"),
                    throttle_duration_sec=5.0)
                continue
            _, events = dm.update(t, pad, float(F))
            for ev in events:
                unit = "kPa" if ev.kind == "BRUISED" else "N"
                scale = 1e-3 if ev.kind == "BRUISED" else 1.0
                self.get_logger().warn(
                    "%s %s on %s pad at t=%.3f: %.2f %s > threshold %.2f %s"
                    % (ev.fruit, ev.kind, ev.finger, ev.t, ev.value * scale, unit,
                       ev.threshold * scale, unit))
                self.pub_ev.publish(String(data=json.dumps(ev.__dict__)))

    # ---------------------------------------------------------- outputs
    def summary(self):
        return {n: dict(stage=dm.spec.stage, cultivar=dm.spec.cultivar,
                        bruised=dm.bruised, crushed=dm.crushed, peaks=dm.peak)
                for n, dm in self.models.items()}

    def _publish_state(self):
        self.pub_st.publish(String(data=json.dumps(self.summary())))

    def write_logs(self):
        if not self.log_dir:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(self.log_dir, "damage_peaks.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["fruit", "cultivar", "stage", "finger", "peak_force_N",
                        "peak_pressure_kPa", "area_at_peak_force_mm2", "truncated",
                        "bruised", "crushed"])
            for n, dm in self.models.items():
                for f, pk in dm.peak.items():
                    w.writerow([n, dm.spec.cultivar, dm.spec.stage, f,
                                "%.4f" % pk["force_N"], "%.2f" % (pk["p_peak_Pa"] / 1e3),
                                "%.3f" % (pk["area_m2"] * 1e6), pk["truncated"],
                                dm.bruised, dm.crushed])
        with open(os.path.join(self.log_dir, "damage_events.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_sim_s", "fruit", "finger", "kind", "value", "threshold"])
            for dm in self.models.values():
                for e in dm.events:
                    w.writerow(["%.4f" % e.t, e.fruit, e.finger, e.kind,
                                "%.4g" % e.value, "%.4g" % e.threshold])


def main(args=None):
    RT.init(args)
    node = DamageMonitor()
    try:
        RT.spin(node)
    finally:
        node.write_logs()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
