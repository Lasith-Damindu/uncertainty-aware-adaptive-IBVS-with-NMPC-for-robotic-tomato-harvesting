#!/usr/bin/env python3
"""stereo_msgs/DisparityImage -> 32FC1 metric depth, registered to the left imager.

    Z = f * T / d

with f and T taken from THE DISPARITY MESSAGE ITSELF (stereo_image_proc fills
them from the left fx and the right Tx), so nothing here restates a focal
length or a baseline. The output is the Gemini 305's depth stream as the device
exposes it in its "Depth + Color" preset: metres, float32, NaN where there is
no measurement, in the colour (left) imager's optical frame.

WHAT COUNTS AS NO MEASUREMENT, and each is counted separately in the periodic
report because they have different causes:
  unmatched    stereo_image_proc marked the pixel invalid (d < min_disparity):
               untextured surface, occlusion, the left-edge band the right
               imager cannot see, or a failed uniqueness / left-right check.
  near_cut     Z below the 305's operating minimum (gemini305.yaml).
  far_cut      Z beyond the 305's operating maximum.
Gaps are REPORTED, never filled. The real device is passive stereo too.

Subscribes:  ~/disparity    stereo_msgs/DisparityImage
             ~/camera_info  the left imager's CameraInfo (relayed with the
                            depth stamp, so depth consumers get intrinsics
                            that pair exactly)
Publishes:   ~/depth        sensor_msgs/Image 32FC1
             ~/depth_info   sensor_msgs/CameraInfo
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo, Image
from stereo_msgs.msg import DisparityImage

from ua_ibvs_sim import gemini305 as G305

SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


class DisparityToDepth(Node):

    def __init__(self):
        super().__init__("disparity_to_depth")
        self.declare_parameter("report_every_n", 30)
        self.every = int(self.get_parameter("report_every_n").value)
        geo = G305.sim_geometry(G305.load())
        self.z_min, self.z_max = geo["min_range_m"], geo["max_range_m"]
        self.info = None
        self.n = 0
        self.acc = np.zeros(4)            # valid, unmatched, near_cut, far_cut
        self.pub = self.create_publisher(Image, "~/depth", 1)
        self.pub_info = self.create_publisher(CameraInfo, "~/depth_info", 1)
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info, SENSOR_QOS)
        self.create_subscription(DisparityImage, "~/disparity", self._on_disp, SENSOR_QOS)
        self.get_logger().info(
            "[stereo depth] Z = f*T/d, gated to the 305 operating range "
            "[%.3f, %.3f] m (gemini305.yaml)" % (self.z_min, self.z_max))

    def _on_info(self, msg):
        self.info = msg

    def _on_disp(self, msg):
        img = msg.image
        if img.encoding != "32FC1":
            self.get_logger().error(
                "[stereo depth] disparity encoding %r, expected '32FC1'; dropped"
                % img.encoding, throttle_duration_sec=5.0)
            return
        if not (msg.t > 0.0 and msg.f > 0.0):
            self.get_logger().error(
                "[stereo depth] f=%.3f T=%.6f: a non-positive baseline or focal "
                "length makes every range 0 or negative; is stereo_info_node "
                "publishing the right CameraInfo?" % (msg.f, msg.t),
                throttle_duration_sec=5.0)
            return
        d = (np.frombuffer(bytes(img.data), dtype=np.float32)
             .reshape(img.height, img.width))
        matched = np.isfinite(d) & (d >= msg.min_disparity) & (d > 0.0)
        z = np.full(d.shape, np.nan, dtype=np.float32)
        z[matched] = (msg.f * msg.t / d[matched]).astype(np.float32)
        near = matched & (z < self.z_min)
        far = matched & (z > self.z_max)
        z[near | far] = np.nan
        valid = matched & ~near & ~far
        self.acc += [valid.sum(), (~matched).sum(), near.sum(), far.sum()]

        out = Image()
        out.header = img.header
        out.height, out.width = img.height, img.width
        out.encoding = "32FC1"
        out.is_bigendian = 0
        out.step = img.width * 4
        out.data = z.tobytes()
        self.pub.publish(out)
        if self.info is not None:
            info = self.info
            info.header = img.header
            self.pub_info.publish(info)

        self.n += 1
        if self.every > 0 and self.n % self.every == 0:
            tot = self.acc.sum()
            self.get_logger().info(
                "[stereo depth] %d frames: valid %.1f%%, unmatched %.1f%%, "
                "near_cut(<%.3f m) %.1f%%, far_cut(>%.2f m) %.1f%% of %d px "
                "(f=%.2f T=%.5f disparity %.0f..%.0f)"
                % (self.n, 100 * self.acc[0] / tot, 100 * self.acc[1] / tot,
                   self.z_min, 100 * self.acc[2] / tot, self.z_max,
                   100 * self.acc[3] / tot, int(tot), msg.f, msg.t,
                   msg.min_disparity, msg.max_disparity))
            self.acc[:] = 0


def main(args=None):
    RT.init(args)
    node = DisparityToDepth()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
