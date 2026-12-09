#!/usr/bin/env python3
"""Labelled ground truth for the crop: where each fruit is AND what it is.

    ros2 run ua_ibvs_sim fruit_ground_truth
    ros2 run ua_ibvs_sim fruit_ground_truth --ros-args -p reach_only:=true

WHY THIS EXISTS. A pose alone does not tell you whether a pick SHOULD have
succeeded. The biological plant carries ten cultivars across six USDA ripeness
stages, with per-fruit diameter, mass, tissue modulus, bioyield and detachment
force derived from measured properties (tomato_plantation_description). A
harvester that picks every red fruit and leaves every green one is doing
selective harvesting; one that picks whatever it can reach is not, and the
difference is invisible from positions. This node is the join between the live
poses and those labels, published on one topic so a controller, a recorder or a
human can all read the same answer.

IT IS PURE OBSERVATION. It subscribes and publishes; it never commands, never
teleports, and is never read back by a controller. Ground truth stays honest
precisely because of that -- the servo laws only ever see camera data.

  ============ THE TRAP THE ROS 1 NODE EXISTED TO AVOID ============
Under Classic the fruit were LINKS of the plant, and the annotations key every
fruit by its `core_link` (e.g. p00_t00_f01_core) -- a name that does not exist
in the simulator, because sdformat's URDF->SDF conversion lumps fixed-joint
children into their parent and every *_core is absorbed into its *_ped2. The
ROS 1 node therefore read the `_attach` joint origin out of the URDF and
composed it onto the live *_ped2 pose, because reporting *_ped2 directly would
bias every label by most of a fruit diameter (the pedicel tip sits one fruit
radius above the centre: 33-36 mm, on fruit 38-43 mm across) -- consistently
enough to look like a calibration error rather than a bookkeeping one.

THAT TRAP IS GONE HERE, and it is worth saying why rather than just deleting
the code. The harvestable crop is no longer links of the plant: fruit_field
spawns each fruit as an INDEPENDENT top-level model whose origin IS the fruit
centre, so the pose that arrives on the bridged stream is already the quantity
wanted. No composition, no lumping, no offset. The labels come from the same
`config/fruit_anchors.yaml` the spawner used, so the join is by construction
rather than by name-matching against a URDF.

What is LOST with that simplification is the un-stripped plant's own fruit --
the deformable multi-node shells with real bioyield. Those are still in
tomato_plantation_description's generated URDFs and are still the right scene
for a bruising or compliance study; they simply cannot be picked. Use
`plantation_harvest` there and this node's ROS 1 ancestor's method; use this
one for harvesting. See ROS2_PORT.md M-30.
"""
import json
import os

import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from ua_ibvs_sim.link_poses import LinkPoseCache, ORACLE_POSE_TOPICS

#: Ripeness -> marker colour, matching what the fruit actually render as.
RIPE_RGB = {
    "green": (0.24, 0.40, 0.16), "breaker": (0.76, 0.50, 0.16),
    "turning": (0.76, 0.50, 0.16), "pink": (0.83, 0.36, 0.20),
    "light_red": (0.86, 0.22, 0.14), "red": (0.80, 0.09, 0.08),
}


class FruitGroundTruth(Node):

    def __init__(self):
        super().__init__("fruit_ground_truth")
        pkg = get_package_share_directory("ua_ibvs_sim")
        d = self.declare_parameter
        # PASS THIS EXPLICITLY ON THE GREENHOUSE WORLD. The label map below is
        # positional -- fruit_NN is the NNth entry of THIS file, because
        # fruit_field spawns in anchor order -- so reading a different table
        # from the one the field used relabels every fruit without erroring.
        # `world:=greenhouse_harvest.world` runs model://tomato_plant_aoc off
        # config/fruit_anchors_aoc.yaml (a subset of fruit_anchors.yaml; its
        # size is derived and printed by make_aoc_plant.py on every
        # regeneration, not transcribed here -- see D-41 and D-46), so this
        # node needs `-p anchors:=.../fruit_anchors_aoc.yaml` there. It is a
        # `ros2 run` tool, not launched, so nothing sets it for you. See D-41.
        d("anchors", os.path.join(pkg, "config", "fruit_anchors.yaml"))
        d("name_prefix", "fruit_")
        d("rate", 2.0)
        d("base_x_world", 0.0)
        d("base_y_world", 0.0)
        d("base_z_world", 1.00)
        # Report only what the arm could actually pick. The shell, not a
        # radius: too close and the arm cannot fold enough to reach, too far
        # and it cannot stretch. Same numbers as grasp_sequencer's own reach
        # test, and they must stay the same numbers.
        d("reach_only", False)
        d("reach_min_m", 0.24)
        d("reach_max_m", 0.32)
        d("reach_z_abs_m", 0.06)
        d("markers", True)
        d("oracle_batch", False)

        def p(n):
            return self.get_parameter(n).value

        self.prefix = p("name_prefix")
        self.base_x = float(p("base_x_world"))
        self.base_y = float(p("base_y_world"))
        self.base_z = float(p("base_z_world"))
        self.reach_only = bool(p("reach_only"))
        self.rmin, self.rmax = float(p("reach_min_m")), float(p("reach_max_m"))
        self.rz = float(p("reach_z_abs_m"))

        with open(p("anchors")) as fh:
            anchors = yaml.safe_load(fh)["fruit_anchors"]
        # fruit_field spawns in anchor order, so index maps straight through.
        # The coupling lives in one place in each node and is named in both.
        self.labels = {"%s%02d" % (self.prefix, i): a
                       for i, a in enumerate(anchors)}

        self.pub = self.create_publisher(String, "~/fruit", 10)
        self.pub_oracle = (self.create_publisher(String, "~/oracle_targets", 10)
                           if p("oracle_batch") else None)
        self.oracle_labels = {}
        if self.pub_oracle is not None:
            self.create_subscription(String, "/fruit_field/oracle_manifest",
                                     self._on_oracle_manifest, QoSProfile(
                                         depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_mk = (self.create_publisher(MarkerArray, "~/markers", 1)
                       if p("markers") else None)
        self.poses = (LinkPoseCache(self, topics=ORACLE_POSE_TOPICS)
                      if self.pub_oracle is not None else LinkPoseCache(self))
        self._warned_zero_oracle_stamp = False
        self._warned = set()
        self.create_timer(1.0 / max(1e-6, float(p("rate"))), self._tick)
        self.get_logger().info(
            "fruit_ground_truth: %d labelled anchors; reporting %s"
            % (len(self.labels),
               "only fruit inside the reach shell r=%.2f..%.2f m"
               % (self.rmin, self.rmax) if self.reach_only else "every fruit"))

    def _reachable(self, world_xyz):
        p = np.asarray(world_xyz, float) - np.array([self.base_x, self.base_y, self.base_z])
        r = float(np.hypot(p[0], p[1]))
        return self.rmin <= r <= self.rmax and abs(p[2]) <= self.rz

    def _on_oracle_manifest(self, msg):
        # The spawner's selected labels own the radius/name association.
        # Anchor-table index order is not spawn order for synthetic layouts.
        self.oracle_labels = json.loads(msg.data)

    def _tick(self):
        if self.pub_oracle is not None:
            snapshot = self.poses.matching_stamped(self.prefix)
            fruit = [dict(id=name, stamp_ns=int(round(stamp*1e9)),
                          xyz_base_m=(np.asarray(xyz)-np.array(
                              [self.base_x, self.base_y, self.base_z])).tolist(),
                          radius_m=float(self.oracle_labels[name]["radius_m"]))
                     for name, (xyz, stamp) in sorted(snapshot.items())
                     if name in self.oracle_labels]
            if fruit:
                # Old/frozen poses retain their age; publication does not
                # manufacture a fresh sensor stamp or extra verification vote.
                stamp_ns = min(f["stamp_ns"] for f in fruit)
                if stamp_ns == 0:
                    if not self._warned_zero_oracle_stamp:
                        self.get_logger().warning(
                            "oracle snapshot has stamp_ns=0; skipping publication")
                        self._warned_zero_oracle_stamp = True
                else:
                    self.pub_oracle.publish(String(data=json.dumps(dict(
                        schema_version=1, base_frame="base_link", fruit=fruit,
                        stamp_ns=stamp_ns))))
        seen = self.poses.matching(self.prefix)
        if not seen:
            return
        arr = MarkerArray()
        if self.pub_mk is not None:
            clear = Marker()
            clear.action = Marker.DELETEALL
            arr.markers.append(clear)

        for i, (name, xyz) in enumerate(sorted(seen.items())):
            a = self.labels.get(name)
            if a is None:
                if name not in self._warned:
                    self._warned.add(name)
                    # LOUD, with both sides named. A fruit in the scene that
                    # the anchor table does not know is a spawner/table
                    # mismatch, and silently reporting it unlabelled would let
                    # a ripeness-selectivity result be computed over fruit
                    # whose ripeness is unknown.
                    self.get_logger().error(
                        "fruit %r is in the scene but not in the anchor table "
                        "(%d entries, %s..%s). Its labels are UNKNOWN and it "
                        "is reported as such -- do not count it in a ripeness "
                        "result." % (name, len(self.labels),
                                     min(self.labels, default="-"),
                                     max(self.labels, default="-")))
                continue
            reach = self._reachable(xyz)
            if self.reach_only and not reach:
                continue
            base = np.asarray(xyz, float) - np.array([self.base_x, self.base_y, self.base_z])
            # One line per fruit, every field named. Parsed by the recorder and
            # read by humans, so it carries units and never a bare number.
            self.pub.publish(String(data=(
                "%s|id=%s|cultivar=%s|ripeness=%s|d=%.4fm|m=%.4fkg|"
                "detach=%.1fN|world=%.4f,%.4f,%.4f|base=%.4f,%.4f,%.4f|"
                "reachable=%s"
                % (name, a.get("id", "?"), a.get("cultivar", "?"),
                   a.get("ripeness", "?"), 2.0 * float(a["radius_m"]),
                   float(a["mass_kg"]),
                   float(a.get("detach_force_N", float("nan"))),
                   xyz[0], xyz[1], xyz[2], base[0], base[1], base[2],
                   "yes" if reach else "no"))))

            if self.pub_mk is None:
                continue
            m = Marker()
            m.header.frame_id = "world"
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = "fruit_gt", i, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (
                float(xyz[0]), float(xyz[1]), float(xyz[2]))
            m.pose.orientation.w = 1.0
            dia = 2.0 * float(a["radius_m"])
            m.scale.x = m.scale.y = m.scale.z = dia
            r, g, b = RIPE_RGB.get(a.get("ripeness"), (0.5, 0.5, 0.5))
            m.color.r, m.color.g, m.color.b = r, g, b
            # Unreachable fruit are drawn transparent, so what the arm can
            # actually get at is visible at a glance rather than computed.
            m.color.a = 0.95 if reach else 0.25
            arr.markers.append(m)

        if self.pub_mk is not None:
            self.pub_mk.publish(arr)


def main(args=None):
    RT.init(args)
    node = FruitGroundTruth()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
