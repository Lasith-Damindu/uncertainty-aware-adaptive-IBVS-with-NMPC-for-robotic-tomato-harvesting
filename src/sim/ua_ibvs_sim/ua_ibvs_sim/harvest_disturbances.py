#!/usr/bin/env python3
"""Seeded wind, occlusion and illumination for the greenhouse pick-and-place.

    ros2 run ua_ibvs_sim harvest_disturbances        (pick_place disturbances:=true)

Readiness T4.2. The bench's disturbance_manager is tied to sim_params.yaml's
single target plant, a world occluder and fixed event lists; this is the same
three streams for the harvest scene, every draw from the episode seed
(harvest_disturbance_model.STREAM), config/harvest_disturbances.yaml.

CLOCK: the schedule runs from the sequencer's first stage after `waiting`, so
the disturbances act on the task, not on the plant settling. Events publish on
/sim/disturbance_events (JSON) for the bag; the full schedule is logged at start.

WIND applies drag to every fruit in /fruit/specs over the bridged persistent
wrench topic (clear, then set; persistent wrenches accumulate). OCCLUSION moves a
spawned, collision-free leaf between the camera and the fruit nearest its optical
axis (ground truth: the disturbance is the simulator's actor). ILLUMINATION
scales the named light's diffuse, whose base is read from the world file.
"""
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
import rclpy.executors
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
import tf2_ros

from ua_ibvs_sim import gz_services as GZ
from ua_ibvs_sim import harvest_disturbance_model as M
from ua_ibvs_sim.link_poses import LinkPoseCache

try:
    from ros_gz_interfaces.msg import Entity, EntityWrench
except ImportError:  # pragma: no cover
    Entity = EntityWrench = None

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def light_base_diffuse(world_path, light):
    root = ET.parse(world_path).getroot()
    for l in root.iter("light"):
        if l.get("name") == light:
            return [float(v) for v in l.findtext("diffuse").split()[:3]]
    raise ValueError("light %r not in %s" % (light, world_path))


class HarvestDisturbances(Node):
    def __init__(self):
        super().__init__("harvest_disturbances")
        pkg = get_package_share_directory("ua_ibvs_sim")
        d = self.declare_parameter
        d("world", "ibvs_bench")
        d("world_file", os.path.join(pkg, "worlds", "greenhouse_harvest.world"))
        d("config", os.path.join(pkg, "config", "harvest_disturbances.yaml"))
        d("seed", 0)
        d("horizon_s", 3600.0)
        d("camera_frame", "gemini305_left_camera_optical_frame")
        p = lambda n: self.get_parameter(n).value
        self.world = p("world")
        self.cfg = yaml.safe_load(open(p("config")))
        self.seed = int(p("seed"))
        H = float(p("horizon_s"))
        w, o, li = self.cfg["wind"], self.cfg["occlusion"], self.cfg["illumination"]
        self.occ = (M.poisson_schedule(M.rng(self.seed, "occlusion"), o["rate_per_min"],
                                       o["duration_s"], H) if o["enabled"] else [])
        self.light = (M.poisson_schedule(M.rng(self.seed, "illumination"), li["rate_per_min"],
                                         li["duration_s"], H, extra=li["scale"])
                      if li["enabled"] else [])
        self.light_base = (light_base_diffuse(p("world_file"), li["light_name"])
                           if li["enabled"] else None)
        self.wind = (M.OUAirSpeed(M.rng(self.seed, "wind"), w["air_speed_sigma_m_s"], w["tau_s"])
                     if w["enabled"] else None)
        self.specs = {}
        self.t0 = None
        self.occ_i = self.light_i = 0
        self.occ_until = self.light_until = None
        self.poses = LinkPoseCache(self)
        self.tf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tf, self)
        self.pub = self.create_publisher(String, "/sim/disturbance_events", 50)
        self.create_subscription(String, "/grasp_sequencer/stage", self._on_stage, LATCHED)
        self.create_subscription(String, "/fruit/specs", self._on_specs, LATCHED)
        if self.wind is not None and EntityWrench is not None:
            self.wind_pub = self.create_publisher(EntityWrench, "/world/%s/wrench/persistent" % self.world, 10)
            self.wind_clear = self.create_publisher(Entity, "/world/%s/wrench/clear" % self.world, 10)
            self.create_timer(1.0 / float(w["tick_hz"]), self._wind_tick)
        self.create_timer(0.05, self._tick)
        if self.occ:
            ok, why = GZ.spawn_sdf(self.world, "disturbance_leaf",
                                   M.leaf_sdf("disturbance_leaf", *o["size_m"]), *o["parked_xyz"])
            self.get_logger().info("[harvest_disturb] leaf spawned: %s %s" % (ok, why))
        sched = dict(seed=self.seed, occlusion=self.occ, illumination=self.light,
                     wind=dict(w) if self.wind is not None else None)
        self.get_logger().info("[harvest_disturb] schedule %s" % json.dumps(sched))
        self._event("schedule", **sched)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _event(self, kind, **kw):
        kw.update(kind=kind, t_sim=self._now(),
                  t_task=None if self.t0 is None else self._now() - self.t0)
        self.pub.publish(String(data=json.dumps(kw, default=float)))

    def _on_stage(self, m):
        name = m.data.split("|", 1)[0]
        if self.t0 is None and name not in ("waiting", "init"):
            self.t0 = self._now()
            self.get_logger().info("[harvest_disturb] task clock started at stage %s" % name)
            self._event("start", stage=name)

    def _on_specs(self, m):
        try:
            self.specs = {s["name"]: s for s in json.loads(m.data)}
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error("unreadable /fruit/specs: %s" % exc)

    def _wind_tick(self):
        if self.t0 is None or not self.specs:
            return
        w = self.cfg["wind"]
        v = self.wind.step(1.0 / float(w["tick_hz"]))
        for name, s in self.specs.items():
            F = M.drag_force(v, float(s["r_equatorial_m"]), w["drag_coefficient"],
                             w["air_density_kg_m3"])
            ent = Entity(name="%s::fruit" % name, type=Entity.LINK)
            self.wind_clear.publish(ent)
            msg = EntityWrench()
            msg.entity = ent
            msg.wrench.force.x, msg.wrench.force.y = float(F[0]), float(F[1])
            self.wind_pub.publish(msg)

    def _camera(self):
        try:
            tr = self.tf.lookup_transform("world", self.get_parameter("camera_frame").value,
                                          Time(), Duration(seconds=0.2))
        except Exception:                                  # noqa: BLE001
            return None, None
        t, q = tr.transform.translation, tr.transform.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        # optical +Z in world: third column of the rotation matrix
        axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        return np.array([t.x, t.y, t.z]), axis

    def _tick(self):
        if self.t0 is None:
            return
        t = self._now() - self.t0
        o, li = self.cfg["occlusion"], self.cfg["illumination"]
        if self.occ_until is not None and t >= self.occ_until:
            GZ.set_pose(self.world, "disturbance_leaf", *o["parked_xyz"])
            self.occ_until = None
            self._event("occlusion_end")
        if self.occ_i < len(self.occ) and t >= self.occ[self.occ_i][0]:
            t_s, dur, _ = self.occ[self.occ_i]
            self.occ_i += 1
            cam, axis = self._camera()
            fruit = {n: self.poses.position(n) for n in self.specs}
            fruit = {n: p for n, p in fruit.items() if p is not None}
            target = M.nearest_to_axis(cam, axis, fruit, 0.6) if cam is not None else None
            if target is None:
                self._event("occlusion_skipped", t_start=t_s, why="no fruit in view or no camera")
            else:
                xyz, yaw = M.occluder_pose(cam, fruit[target], o["fraction_toward_camera"])
                ok, why = GZ.set_pose(self.world, "disturbance_leaf", *xyz, yaw=yaw)
                self.occ_until = t + dur
                self._event("occlusion", fruit=target, duration_s=dur, xyz=xyz.tolist(),
                            ok=ok, detail=str(why)[:120])
        if self.light_until is not None and t >= self.light_until:
            GZ.set_light_diffuse(self.world, li["light_name"], *self.light_base)
            self.light_until = None
            self._event("illumination_end")
        if self.light_i < len(self.light) and t >= self.light[self.light_i][0]:
            t_s, dur, scale = self.light[self.light_i]
            self.light_i += 1
            c = np.clip(np.asarray(self.light_base) * scale, 0.0, 1.0)
            ok, why = GZ.set_light_diffuse(self.world, li["light_name"], *c)
            self.light_until = t + dur
            self._event("illumination", scale=scale, duration_s=dur, ok=ok)


def main():
    rclpy.init()
    node = HarvestDisturbances()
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
