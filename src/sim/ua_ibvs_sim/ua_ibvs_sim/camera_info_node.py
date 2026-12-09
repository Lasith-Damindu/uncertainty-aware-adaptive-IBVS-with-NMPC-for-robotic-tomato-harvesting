#!/usr/bin/env python3
"""
CameraInfo for the simulated Gemini 305 - probed first, synthesised only if needed.

WHY THIS NODE EXISTS AT ALL.

Under Gazebo Classic the depth camera plugin published no CameraInfo, ever.
Measured 2026-08-17 against the Noetic binary gazebo_plugins 2.9.3-1focal:

    $ nm -DC /opt/ros/noetic/lib/libgazebo_ros_openni_kinect.so | grep Publish
      00000000000252d0 T gazebo::GazeboRosOpenniKinect::PublishCameraInfo()
    $ objdump -dC ... | (scan every branch target for that symbol)
      the ONLY branches to it are inside the function itself

i.e. defined, never called. Switching plugins was not a workaround:
libgazebo_ros_depth_camera.so had the identical defect.

UNDER GAZEBO FORTRESS THE SIMULATOR DOES PUBLISH IT. The gz Sensors system
emits camera_info on the sensor's own topic and ros_gz_bridge carries it to
/gemini305/color/camera_info (config/gz_bridge.yaml). So on a correctly bridged
Fortress run this node should PROBE, find real messages, and stay silent.

THAT IS EXACTLY WHY IT IS KEPT. It was written to probe before publishing, so
it needs no edit to become a no-op - and its report is now the check that the
bridge is actually working. A run whose metadata says synthesised on Fortress
is a run with a broken bridge, and that is worth knowing loudly rather than
never. See docs/migration/ROS2_PORT.md M-12 and DESIGN_DECISIONS.md D-15.

MATH_SPEC 1.1 forbids synthesising fx. That rule binds the CONTROLLER, which
must take intrinsics only from sensor_msgs/CameraInfo - and it still does. The
simulator has to originate a CameraInfo from somewhere. Deviation recorded as
D-15.

THE PROBE IS PER TOPIC, and that was measured, not assumed. Under Classic:

    RGB camera_info      published by the plugin       (2 msgs in probe)
    depth camera_info    NEVER published               (0 msgs in 20 s)

GazeboRosOpenniKinect inherited GazeboRosCameraUtils, whose OWN
PublishCameraInfo() was alive and covered the RGB stream. It was the DERIVED
override - the one that would publish the depth stream's info - that had no
caller. So the two topics are probed independently: assuming from RGB that
depth is fine leaves the depth intrinsics missing, and assuming from depth
that RGB is broken would override a perfectly good message.

A topic that produces any message is left alone forever and reported as
simulator-sourced. Only on a measured zero does this node advertise that
topic, and it says so at ERROR level so a silent substitution is impossible.

The synthesis is not a guess - it is the same pinhole relation the renderer
itself uses, driven by the SAME xacro args the <camera> block was given:

    fx = fy = (width/2) / tan(hfov/2)          cx = width/2,  cy = height/2

That formula was verified against the simulator's own depth/points cloud over
165 115 pixels: synthesised 349.23 vs measured 348.68 (+0.16 %). A silent
fallback to a default 60 deg FOV would have given 554.25 (+59 %).

Publishes (per topic, only where the simulator does not):
    /gemini305/color/camera_info      sensor_msgs/CameraInfo
    /gemini305/depth_gt/camera_info   sensor_msgs/CameraInfo

The geometry it synthesises from is the Gemini 305's own, read from
potato_arm_description/config/gemini305.yaml when a parameter is left at its
"unset" default (width/height 0, hfov <= 0) - the same file the renderer is
built from, so the two cannot disagree (D-55). bringup.launch.py passes the
values it derived from that file explicitly.
Always publishes:
    /sim/camera_info_source    std_msgs/String, TRANSIENT_LOCAL. One of
                               "simulator", "synthesised", or
                               "rgb=<src> depth=<src>" when the two differ.
                               Every episode's metadata records it, because
                               MATH_SPEC 1.1 makes fx load-bearing for every
                               1/Z term and a result that cannot say where fx
                               came from cannot be audited.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-12)
---------------------------------------------------
* CameraInfo's fields are d/k/r/p in ROS 2, not D/K/R/P.
* The probe was a blocking `while rospy.Time.now() < deadline` loop. rclpy has
  no equivalent that can run inside a node's own executor, so it is now a
  one-shot timer: subscribe, wait probe_s, decide. The guarantee that matters
  is unchanged -- no publisher of this node's exists until after the decision,
  so a probe can never observe its own output.
* `latch=True` -> TRANSIENT_LOCAL durability.
"""
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

LATCHED_QOS = QoSProfile(depth=1,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)
SENSOR_QOS = QoSProfile(depth=1,
                        reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


class CameraInfoProvider(Node):

    def __init__(self):
        super().__init__("camera_info_node")

        self.declare_parameter("width", 0)        # 0 = gemini305.yaml sim.width
        self.declare_parameter("height", 0)       # 0 = gemini305.yaml sim.height
        self.declare_parameter("hfov", -1.0)      # <= 0 = the spec colour HFOV
        self.declare_parameter("frame_id", "camera_left_optical_frame")
        self.declare_parameter("rate", 30.0)
        self.declare_parameter("probe_s", 8.0)
        self.declare_parameter("rgb_info_topic", "/gemini305/color/camera_info")
        self.declare_parameter("depth_info_topic", "/gemini305/depth_gt/camera_info")
        self.declare_parameter("image_topic", "/gemini305/color/image_raw")

        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.hfov = float(self.get_parameter("hfov").value)
        if self.width <= 0 or self.height <= 0 or self.hfov <= 0.0:
            from ua_ibvs_sim import gemini305 as G305
            geo = G305.sim_geometry(G305.load(), self.width or None,
                                    self.height or None)
            self.width, self.height = geo["width"], geo["height"]
            if self.hfov <= 0.0:
                self.hfov = geo["hfov_rad"]
        self.frame_id = self.get_parameter("frame_id").value
        self.rate_hz = float(self.get_parameter("rate").value)
        self.probe_s = float(self.get_parameter("probe_s").value)
        self.rgb_topic = self.get_parameter("rgb_info_topic").value
        self.depth_topic = self.get_parameter("depth_info_topic").value
        self.image_topic = self.get_parameter("image_topic").value

        if not (self.width > 0 and self.height > 0
                and 0.0 < self.hfov < math.pi):
            raise ValueError(
                "bad camera geometry: width=%d height=%d hfov=%.4f"
                % (self.width, self.height, self.hfov))

        self.pub_source = self.create_publisher(
            String, "/sim/camera_info_source", LATCHED_QOS)
        self.info = self._synthesise()
        self.last_image_stamp = None

        # ---- probe: subscribe now, decide once, publish nothing until then.
        self._seen = {self.rgb_topic: 0, self.depth_topic: 0}
        self._probe_subs = [
            self.create_subscription(
                CameraInfo, t, (lambda _m, tt=t: self._count(tt)), 10)
            for t in (self.rgb_topic, self.depth_topic)]
        self._decided = False
        self._probe_timer = self.create_timer(self.probe_s, self._decide)
        self.get_logger().info(
            "[camera_info] probing %s and %s for %.1f s before publishing "
            "anything" % (self.rgb_topic, self.depth_topic, self.probe_s))

    def _count(self, topic):
        self._seen[topic] += 1

    # ------------------------------------------------------------------ model
    def _synthesise(self):
        """Exact pinhole intrinsics from the renderer's own (width, hfov).

        fx = (w/2)/tan(hfov/2) is the projection the simulated camera applies,
        not an approximation of it, so this is the same number the simulator
        would publish.
        """
        fx = (self.width / 2.0) / math.tan(self.hfov / 2.0)
        fy = fx                      # square pixels: the renderer has no skew
        cx = self.width / 2.0
        cy = self.height / 2.0

        info = CameraInfo()
        info.header.frame_id = self.frame_id
        info.width = self.width
        info.height = self.height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [fx, 0.0, cx,
                  0.0, fy, cy,
                  0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0,
                  0.0, 1.0, 0.0,
                  0.0, 0.0, 1.0]
        # Tx = 0: this is the LEFT camera of the pair, and the depth image is
        # already registered to it. A nonzero Tx here would silently shift
        # every reprojection by the baseline.
        info.p = [fx, 0.0, cx, 0.0,
                  0.0, fy, cy, 0.0,
                  0.0, 0.0, 1.0, 0.0]
        return info

    # -------------------------------------------------------------- decision
    def _decide(self):
        if self._decided:
            return
        self._decided = True
        self._probe_timer.cancel()

        live = {t: (n > 0) for t, n in self._seen.items()}
        for t, n in sorted(self._seen.items()):
            self.get_logger().info(
                "[camera_info] probe %s: %d msgs in %.1f s (threshold >0 to "
                "defer to the simulator)" % (t, n, self.probe_s))

        # The probe subscriptions have done their job; drop them so they cannot
        # keep counting against a topic this node is about to publish on.
        for sub in self._probe_subs:
            self.destroy_subscription(sub)
        self._probe_subs = []

        missing = [t for t, ok in live.items() if not ok]
        source = "rgb=%s depth=%s" % (
            "simulator" if live[self.rgb_topic] else "synthesised",
            "simulator" if live[self.depth_topic] else "synthesised")
        if not missing:
            source = "simulator"
        elif len(missing) == 2:
            source = "synthesised"
        self.pub_source.publish(String(data=source))

        if not missing:
            self.get_logger().info(
                "[camera_info] the simulator publishes both topics; this node "
                "stays silent. Source = simulator.")
            return

        fx = self.info.k[0]
        self.get_logger().error(
            "[camera_info] 0 CameraInfo seen on %s in %.1f s; SYNTHESISING "
            "there from the renderer's own geometry (%dx%d, hfov=%.4f rad) -> "
            "fx=fy=%.2f cx=%.1f cy=%.1f. Under Fortress this means the "
            "ros_gz_bridge is not carrying that topic - check "
            "config/gz_bridge.yaml. Source = %s."
            % (", ".join(sorted(missing)), self.probe_s, self.width,
               self.height, self.hfov, fx, self.info.k[2], self.info.k[5],
               source))

        self._pubs = [self.create_publisher(CameraInfo, t, LATCHED_QOS)
                      for t in missing]

        # Stamp from the image stream when one is available so camera_info and
        # image share a time base; any downstream approximate-time sync needs
        # that, and a free-running clock here would pair a fresh info with a
        # stale frame.
        self.create_subscription(Image, self.image_topic, self._on_image,
                                 SENSOR_QOS)
        self.create_timer(1.0 / max(self.rate_hz, 0.1), self._publish)

    def _on_image(self, msg):
        self.last_image_stamp = msg.header.stamp

    def _publish(self):
        self.info.header.stamp = (self.last_image_stamp
                                  if self.last_image_stamp is not None
                                  else self.get_clock().now().to_msg())
        for pub in self._pubs:
            pub.publish(self.info)


def main(args=None):
    RT.init(args)
    try:
        node = CameraInfoProvider()
    except Exception as exc:        # a silent intrinsics failure is the worst
        print("[camera_info] fatal: %s" % exc, file=sys.stderr)  # bug class here
        if rclpy.ok():
            rclpy.shutdown()
        raise SystemExit(1)
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
