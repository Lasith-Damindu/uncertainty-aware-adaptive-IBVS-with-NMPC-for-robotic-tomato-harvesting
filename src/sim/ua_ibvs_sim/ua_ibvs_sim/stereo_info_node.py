#!/usr/bin/env python3
"""A ROS-convention stereo CameraInfo pair, with the baseline measured from TF.

WHY THIS NODE EXISTS. stereo_image_proc reads the baseline out of the RIGHT
camera's projection matrix, Tx = P[3] = -fx * B, and expects the LEFT camera's
Tx to be 0 (sensor_msgs/CameraInfo). Fortress does not publish that pair.
MEASURED 2026-09-16 with both Gemini 305 imagers on camera_link: the LEFT
(rgbd) camera_info carried P[3] = -5.371 = -fx * 0.018 and the RIGHT carried
P[3] = 0 -- the baseline on the wrong camera. Fed as-is, stereo_image_proc reads
a zero baseline and every range is 0. With a single camera the left P[3] is 0,
so this only appears when the second imager exists. Both infos are therefore
republished: left with Tx = 0, right with Tx = -fx * B. No workspace consumer
reads P from /gemini305/color/camera_info (they use K), but anything that does
would be shifted by Tx/Z pixels there in stereo mode; D-55 records it.

B IS MEASURED, NOT COPIED. It is the +x offset of the right optical frame in the
left optical frame, read from TF - i.e. from the same URDF joints that placed
the two rendered eyes - and it is compared against gemini305.yaml's baseline_m.
A disagreement is reported with both numbers and the node REFUSES to publish:
a wrong B is a constant scale error on every stereo range.

RAW IS RECTIFIED ONLY IF THE GEOMETRY SAYS SO, and that is checked rather than
assumed. stereo_image_proc wants rectified images; this launch feeds it the
raw renders. That is exact when, and only when, (a) both imagers have zero
distortion, (b) identical intrinsics, and (c) the right optical frame is a pure
+x translation of the left one. Each is asserted on arrival, with the measured
value and the tolerance, and a failure stops publication instead of letting
the matcher search the wrong epipolar line.

Subscribes:  ~/left_info   (the colour/left imager's raw CameraInfo)
             ~/right_info  (the right imager's raw CameraInfo)
Publishes:   ~/left_info_stereo    left CameraInfo with P[3] = 0
             ~/right_info_stereo   right CameraInfo with P[3] = -fx * B
"""
import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo
import tf2_ros

from ua_ibvs_sim import gemini305 as G305

# Same profile the image pipeline uses: best effort, newest only.
SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


class StereoInfo(Node):

    def __init__(self):
        super().__init__("stereo_info_node")
        d = self.declare_parameter
        d("left_frame", "camera_left_optical_frame")
        d("right_frame", "camera_right_optical_frame")
        # TOLERANCES ARE SET BY EFFECT, NOT BY FLOAT NOISE. MEASURED: the two
        # Fortress sensors' K differ by 9.1e-6 px at identical settings, which
        # a 1e-6 px tolerance refused. 1e-3 px of K mismatch moves a disparity
        # by < 1.1e-3 px across this 94 deg image -- three orders below SGBM's
        # 1/16 px step -- so it is the tightest tolerance that still means
        # something. Baseline and rectification stay at 1e-6: both come from
        # one YAML through one xacro, and TF reproduces them to ~1e-9.
        d("baseline_tol_m", 1.0e-6)
        d("rectified_tol", 1.0e-6)        # rotation / off-axis translation
        d("intrinsics_tol_px", 1.0e-3)
        p = lambda n: self.get_parameter(n).value         # noqa: E731
        self.left_frame, self.right_frame = p("left_frame"), p("right_frame")
        self.b_tol = float(p("baseline_tol_m"))
        self.r_tol = float(p("rectified_tol"))
        self.k_tol = float(p("intrinsics_tol_px"))

        self.spec_b = float(G305.load()["baseline_m"])
        self.baseline = None
        self.left = None
        self.refused = None
        self.published = 0

        self.tf_buf = tf2_ros.Buffer()
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self)
        self.pub = self.create_publisher(CameraInfo, "~/right_info_stereo", 10)
        self.pub_left = self.create_publisher(CameraInfo, "~/left_info_stereo", 10)
        self.create_subscription(CameraInfo, "~/left_info", self._on_left, SENSOR_QOS)
        self.create_subscription(CameraInfo, "~/right_info", self._on_right, SENSOR_QOS)
        self.get_logger().info(
            "[stereo_info] baseline from TF %s -> %s, spec baseline_m=%.4f"
            % (self.left_frame, self.right_frame, self.spec_b))

    def _measure_baseline(self):
        try:
            tr = self.tf_buf.lookup_transform(
                self.left_frame, self.right_frame, Time(), Duration(seconds=0.1))
        except Exception:                                  # noqa: BLE001
            return None
        t, q = tr.transform.translation, tr.transform.rotation
        # rotation angle of the relative transform; 0 for a rectified pair
        angle = 2.0 * math.acos(min(1.0, abs(q.w)))
        bad = []
        if angle > self.r_tol:
            bad.append("relative rotation %.3e rad > tol %.1e" % (angle, self.r_tol))
        if abs(t.y) > self.r_tol or abs(t.z) > self.r_tol:
            bad.append("right eye off the x axis: y=%.3e z=%.3e > tol %.1e"
                       % (t.y, t.z, self.r_tol))
        if t.x <= 0.0:
            bad.append("right eye at x=%.4f in the left optical frame; a right "
                       "imager must be at +x" % t.x)
        elif abs(t.x - self.spec_b) > self.b_tol:
            bad.append("TF baseline %.6f m vs gemini305.yaml baseline_m %.6f: "
                       "|d|=%.2e > tol %.1e" % (t.x, self.spec_b,
                                                abs(t.x - self.spec_b), self.b_tol))
        if bad:
            self._refuse("; ".join(bad))
            return None
        return float(t.x)

    def _refuse(self, why):
        if why != self.refused:
            self.get_logger().error("[stereo_info] NOT publishing: %s" % why)
            self.refused = why

    def _on_left(self, msg):
        self.left = msg

    def _on_right(self, msg):
        if self.left is None:
            return
        if self.baseline is None:
            self.baseline = self._measure_baseline()
            if self.baseline is None:
                return
            self.get_logger().info(
                "[stereo_info] baseline MEASURED from TF: %.6f m (spec %.6f)"
                % (self.baseline, self.spec_b))
        bad = []
        dl = np.abs(np.asarray(self.left.d, float)) if len(self.left.d) else np.zeros(1)
        dr = np.abs(np.asarray(msg.d, float)) if len(msg.d) else np.zeros(1)
        if dl.max() > self.r_tol or dr.max() > self.r_tol:
            bad.append("non-zero distortion: left max|d|=%.3e right max|d|=%.3e "
                       "> tol %.1e, raw images are not rectified"
                       % (dl.max(), dr.max(), self.r_tol))
        kd = np.abs(np.asarray(self.left.k) - np.asarray(msg.k)).max()
        if kd > self.k_tol:
            bad.append("left/right K differ by %.3e px > tol %.1e" % (kd, self.k_tol))
        if (msg.width, msg.height) != (self.left.width, self.left.height):
            bad.append("left %dx%d vs right %dx%d" % (self.left.width,
                       self.left.height, msg.width, msg.height))
        if bad:
            self._refuse("; ".join(bad))
            return
        left = self._with_tx(self.left, 0.0)
        right = self._with_tx(msg, -msg.p[0] * self.baseline)
        # One stamp for the pair: the right message's, which is the one the
        # right image carries. The left imager renders in the same tick.
        left.header.stamp = msg.header.stamp
        self.pub_left.publish(left)
        self.pub.publish(right)
        self.published += 1
        if self.published == 1:
            self.get_logger().info(
                "[stereo_info] first pair: fx=%.3f; simulator published "
                "left Tx=%.5f right Tx=%.5f; republished left Tx=0.00000 right "
                "Tx=%.5f (= -fx*B, B=%.6f m)"
                % (msg.p[0], self.left.p[3], msg.p[3], right.p[3], self.baseline))

    @staticmethod
    def _with_tx(msg, tx):
        out = CameraInfo()
        out.header = msg.header
        out.height, out.width = msg.height, msg.width
        out.distortion_model = msg.distortion_model
        out.d, out.k, out.r = list(msg.d), list(msg.k), list(msg.r)
        p = list(msg.p)
        p[3] = tx
        out.p = p
        out.binning_x, out.binning_y, out.roi = msg.binning_x, msg.binning_y, msg.roi
        return out


def main(args=None):
    RT.init(args)
    node = StereoInfo()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
