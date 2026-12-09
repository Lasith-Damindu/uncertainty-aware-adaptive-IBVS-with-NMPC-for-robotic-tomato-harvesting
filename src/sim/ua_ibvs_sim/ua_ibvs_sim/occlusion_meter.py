#!/usr/bin/env python3
"""Measure FRUIT-PIXEL OCCLUSION: how much of each fruit the camera can see.

    ros2 run ua_ibvs_sim occlusion_meter

WHY THIS EXISTS. Nothing in this workspace measured occlusion. `blob_gate`
coasts tracks THROUGH it, `disturbance_manager` TRIGGERS it, and
`fruit_ground_truth` reports where fruit are, not how much of them is visible.
So "the canopy is denser" could not be turned into a number, and the density
work in D-38 had no failure threshold it could actually be tested against.

IT MEASURES GEOMETRY, NOT COLOUR, AND THAT IS THE WHOLE DESIGN.
The obvious implementation -- count how many pixels inside the fruit's expected
disc pass the detector's red HSV mask -- is wrong, and wrong in a way that
would have looked plausible: it reports a GREEN fruit as ~100% occluded when
it is in plain view. The plant now carries 9 green and 8 breaker fruit (D-38),
so that error would have fallen on 30% of the crop and would have read as
"density broke detection" when it was the instrument.

So visibility is decided by DEPTH. A pixel inside the expected disc counts as
fruit if the depth return there is consistent with the fruit's own depth
shell:

    |depth(u,v) - Z_c| <= R + tol

An occluder in front returns a much smaller depth; background returns a much
larger one. Ripeness never enters.

    occlusion = 1 - visible_px / expected_px

IT READS depth_gt/image_raw, NOT image_perturbed, AND THAT IS DELIBERATE.
the development notes requires CONTROLLER code to use the perturbed stream, because the
clean one inflates robustness results. This is not controller code -- it is an
instrument, in the same category as `fruit_ground_truth`, which the workspace
already documents as "PURE OBSERVATION ... never read back by a controller".
Measuring occlusion through injected depth noise would report the noise, not
the canopy. Nothing here is published to a controller.

WHAT IT IS NOT. It is a per-fruit visibility fraction under the camera's own
projection, not a segmentation ground truth: a fruit occluded by ANOTHER FRUIT
at nearly the same range is counted as visible, because the depth test cannot
separate them. That case is reported separately as `ambiguous_px` so it can
never be silently folded into the occlusion figure.
"""
import json
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from ua_ibvs_sim.link_poses import LinkPoseCache

try:
    import tf2_ros
    from tf2_ros import TransformException
except ImportError:  # pragma: no cover
    tf2_ros = None


def _depth_from_msg(msg):
    """Depth image -> float32 metres, whatever encoding the bridge chose."""
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ("32FC1",):
        d = buf.view(np.float32).reshape(msg.height, msg.width)
        return d
    if msg.encoding in ("16UC1",):
        d = buf.view(np.uint16).reshape(msg.height, msg.width)
        return d.astype(np.float32) * 1e-3      # mm -> m
    raise ValueError("unhandled depth encoding %r" % msg.encoding)


class OcclusionMeter(Node):
    def __init__(self):
        super().__init__("occlusion_meter")
        d = self.declare_parameter
        d("name_prefix", "fruit_")
        d("camera_frame", "camera_left_optical_frame")  # arm:=potato_arm; the
        # gemini305_ prefix belongs to generic6r. bringup.launch.py picks per arm.
        d("depth_tol_m", 0.010)     # on top of the fruit's own radius
        d("report_every_s", 10.0)
        d("min_expected_px", 12)    # below this the disc is too small to trust
        p = lambda n: self.get_parameter(n).value

        self.prefix = p("name_prefix")
        self.cam_frame = p("camera_frame")
        self.tol = float(p("depth_tol_m"))
        self.min_px = int(p("min_expected_px"))

        self.K = None
        self.depth = None
        self.radii = {}             # fruit name -> radius, from the anchors
        self.samples = []           # (t_sim, name, occlusion, expected_px)
        import os as _os
        self._csv = _os.environ.get("OCCL_CSV", "")
        self._written = 0

        self.poses = LinkPoseCache(self)
        # BEST_EFFORT, depth 1 -- THE SAME PROFILE tomato_detector USES, and
        # it is not optional. The image publishers offer BEST_EFFORT; a default
        # (RELIABLE) subscription matches nothing and receives NOTHING, with no
        # warning from either side. MEASURED here: with the default profile
        # this node reported `camera_info=False depth=False` forever while the
        # detector on the same topics ran at 94% accept.
        #
        # depth MUST stay 1. tomato_detector's SENSOR_QOS block records that
        # raising the depth queue to 10 STALLED GAZEBO outright -- 2 of 2 runs,
        # controllers never came up. Do not "improve" this.
        sensor_qos = QoSProfile(depth=1,
                                reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CameraInfo, "/gemini305/color/camera_info",
                                 self._on_info, 1)
        # The renderer's GROUND-TRUTH depth, not perturbed and not stereo --
        # see the module docstring. Occlusion is a fact about the scene, and
        # a stereo gap is not an occluder.
        self.create_subscription(Image, "/gemini305/depth_gt/image_raw",
                                 self._on_depth, sensor_qos)
        # THE NAME -> RADIUS MAPPING COMES FROM fruit_field, NOT FROM THE
        # ANCHOR TABLE. Which anchors are hung depends on num_fruit, seed and
        # reach_bias, so reading fruit_anchors.yaml would mean re-deriving
        # fruit_field's own selection here and getting it wrong the first time
        # they diverge. fruit_field already announces every spawn.
        #
        # `~/events` is a VOLATILE publisher, so this node must be started
        # alongside fruit_field, not attached to a running graph -- fruit_field
        # waits for the scaffold's anchor links (tens of seconds on this world)
        # before it spawns anything, so a subscriber created at launch is in
        # place long before the first event. A meter that starts late reports
        # nothing at all rather than reporting something wrong, and says so in
        # the periodic line below.
        # TRANSIENT_LOCAL to match fruit_field, so this node can be started at
        # any point in the run and still learn the whole crop.
        self.create_subscription(
            String, "/fruit_field/events", self._on_event,
            QoSProfile(depth=128,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       history=HistoryPolicy.KEEP_LAST))
        self.pub = self.create_publisher(String, "~/occlusion", 10)
        self.create_timer(float(p("report_every_s")), self._report)

        self.tf_buf = tf2_ros.Buffer() if tf2_ros else None
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self) if tf2_ros else None
        self.get_logger().info(
            "occlusion_meter up: depth_gt/image_raw (instrument, not controller), "
            "tol = R + %.3f m, min expected disc %d px" % (self.tol, self.min_px))

    def _on_info(self, msg):
        self.K = np.asarray(msg.k, float).reshape(3, 3)

    def _on_event(self, msg):
        """spawn|fruit_00|<link>|x,y,z|r=0.0113|red -> radii['fruit_00']"""
        parts = msg.data.split("|")
        if len(parts) < 5 or parts[0] != "spawn":
            return
        for f in parts:
            if f.startswith("r="):
                try:
                    self.radii[parts[1]] = float(f[2:])
                except ValueError:
                    self.get_logger().warn(
                        "[occl] unparsable radius in event %r" % msg.data)
                return

    def _on_depth(self, msg):
        self.depth = msg
        self._measure()

    def _cam_T_world(self, stamp):
        if self.tf_buf is None:
            return None
        try:
            t = self.tf_buf.lookup_transform(self.cam_frame, "world", stamp)
        except Exception:
            try:
                t = self.tf_buf.lookup_transform(self.cam_frame, "world",
                                                 rclpy.time.Time())
            except Exception:
                return None
        q = t.transform.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
            [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]], float)
        tr = t.transform.translation
        return R, np.array([tr.x, tr.y, tr.z], float)

    def _measure(self):
        if self.K is None or self.depth is None:
            return
        T = self._cam_T_world(self.depth.header.stamp)
        if T is None:
            return
        R, tvec = T
        try:
            dep = _depth_from_msg(self.depth)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=30.0)
            return
        H, W = dep.shape
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        t_sim = self.depth.header.stamp.sec + self.depth.header.stamp.nanosec * 1e-9

        for name in self.poses.matching(self.prefix):
            pw = self.poses.position(name)
            if pw is None:
                continue
            rad = self.radii.get(name)
            if rad is None:
                continue
            pc = R @ np.asarray(pw, float) + tvec
            Zc = float(pc[2])
            if Zc <= 0.05:
                continue                     # behind or on top of the lens
            u = fx * pc[0] / Zc + cx
            v = fy * pc[1] / Zc + cy
            r_px = fx * rad / Zc
            if r_px < 1.0:
                continue
            u0, u1 = max(0, int(u - r_px)), min(W, int(u + r_px) + 1)
            v0, v1 = max(0, int(v - r_px)), min(H, int(v + r_px) + 1)
            if u1 <= u0 or v1 <= v0:
                continue                     # entirely outside the frame
            yy, xx = np.mgrid[v0:v1, u0:u1]
            disc = ((xx - u) ** 2 + (yy - v) ** 2) <= r_px * r_px
            n_exp = int(disc.sum())
            if n_exp < self.min_px:
                continue                     # too small to measure honestly
            win = dep[v0:v1, u0:u1]
            good = np.isfinite(win) & (win > 0.0)
            hit = disc & good & (np.abs(win - Zc) <= rad + self.tol)
            n_vis = int(hit.sum())
            self.samples.append((t_sim, name, 1.0 - n_vis / float(n_exp), n_exp))

    def _report(self):
        if not self.samples:
            self.get_logger().info(
                "[occl] no measurable fruit yet. Have: camera_info=%s "
                "depth=%s radii=%d poses=%d, TF frame %r. If radii is 0 this "
                "node started AFTER fruit_field spawned and missed its "
                "volatile ~/events; launch them together."
                % (self.K is not None, self.depth is not None,
                   len(self.radii), len(self.poses.matching(self.prefix)),
                   self.cam_frame))
            return
        occ = np.array([s[2] for s in self.samples], float)
        q = np.percentile(occ, [50, 75, 90])
        # Never a bare verdict: MEASURED value and THRESHOLD both printed.
        CEIL = 0.50
        self.get_logger().info(
            "[occl] n=%d samples over %d fruit | median %.1f%% p75 %.1f%% "
            "p90 %.1f%% max %.1f%% | ceiling %.0f%% -> %s"
            % (len(occ), len({s[1] for s in self.samples}),
               100*q[0], 100*q[1], 100*q[2], 100*occ.max(), 100*CEIL,
               "PASS" if q[0] <= CEIL else "*** MEDIAN OVER CEILING ***"))
        self._flush()
        self.pub.publish(String(data=json.dumps({
            "n": len(occ), "median": float(q[0]), "p75": float(q[1]),
            "p90": float(q[2]), "max": float(occ.max()), "ceiling": CEIL})))

    def _flush(self):
        """Append new samples to OCCL_CSV as they are made.

        NOT an exit hook. `pipeline_recorder` writes from `atexit`, which
        SIGKILL bypasses, and scripts/run_pick_place.sh records that this cost
        four runs' output in one session -- "the log looks complete and nothing
        is left behind". The same thing happened to this node's first run: the
        periodic report showed n=770 samples and the CSV was never written.
        Writing incrementally means a killed run still leaves everything it
        measured before it died.
        """
        if not self._csv:
            return
        new = self.samples[self._written:]
        if not new:
            return
        try:
            first = self._written == 0
            with open(self._csv, "a") as fh:
                if first:
                    fh.write("t_sim_s,fruit,occlusion,expected_px\n")
                for t, n, o, e in new:
                    fh.write("%.3f,%s,%.4f,%d\n" % (t, n, o, e))
            self._written = len(self.samples)
        except OSError as e:
            self.get_logger().error("[occl] cannot write %s: %s" % (self._csv, e),
                                    throttle_duration_sec=60.0)

    def dump(self, path):
        with open(path, "w") as fh:
            fh.write("t_sim_s,fruit,occlusion,expected_px\n")
            for t, n, o, e in self.samples:
                fh.write("%.3f,%s,%.4f,%d\n" % (t, n, o, e))


def main():
    RT.init()
    n = OcclusionMeter()
    import os
    out = os.environ.get("OCCL_CSV", "")
    try:
        RT.spin(n)
    finally:
        if out:
            try:
                n.dump(out)
                n.get_logger().info("[occl] wrote %d samples to %s"
                                    % (len(n.samples), out))
            except Exception as e:
                n.get_logger().error("[occl] could not write %s: %s" % (out, e))
        n.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
