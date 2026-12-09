#!/usr/bin/env python3
"""
Seeded depth degradation, applied downstream of the simulated sensor.

Why not use the sensor's own <noise> tag: it is not seeded, not sweepable at
runtime, and applies a constant sigma. Real stereo error grows with range,
    sigma_Z(Z) = sigma0 + k_quad * Z^2
which is precisely the term that breaks classical IBVS (Z enters L_s as 1/Z).
Sweeping k_quad is therefore the core robustness experiment, and it has to be a
controlled, reproducible input - not a simulator side effect.

Subscribes: ~input_depth_topic   (32FC1, metres; see depth_source below)
            ~input_info_topic
Publishes:  /gemini305/depth/image_perturbed        (32FC1, metres)
            /gemini305/depth/image_mm               (16UC1, mm)  [optional]
            /gemini305/depth/camera_info_perturbed  (relayed, unchanged intrinsics)

CONTROLLER CODE SUBSCRIBES TO image_perturbed, NEVER the ground truth. The
clean stream inflates every robustness result (the development notes).

TWO DEPTH SOURCES, ONE OUTPUT (DESIGN_DECISIONS D-55). The camera is an Orbbec
Gemini 305, and bringup.launch.py tells this node which of its depth streams
feeds the controller:

  depth_source=render   /gemini305/depth_gt/image_raw, the renderer's exact
                        depth. It has no sensor error at all, so the seeded
                        model below is applied, AND the 305's operating range
                        (gemini305.yaml) is enforced: the renderer measures
                        from its near plane to the horizon, the camera does not.
  depth_source=stereo   /gemini305/stereo/depth/image_raw, SGBM on the two
                        rendered imagers. Its error, gaps and range limit are
                        the matcher's own, so NO synthetic noise, dropout or
                        quantisation is added -- that would count stereo error
                        twice. The range gate is re-applied (a no-op on
                        disparity_to_depth's output) so both modes publish the
                        same validity contract.

`sigma0_m: sensor` / `k_quad: sensor` in sim_params.yaml derive the model from
the camera's published precision (ua_ibvs_sim.gemini305.depth_noise_model); a
number there still overrides, which is how k_quad stays a sweep axis.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-15)
---------------------------------------------------
* The /sim/depth_noise and /sim/episode/seed globals are gone with ROS 1's
  global parameter server; both now come from the one condition file, loaded
  through sim_config.
* cv_bridge is no longer used. A 32FC1 image is a flat float32 buffer, and
  numpy reads and writes it directly -- which removes a compiled dependency
  from the hot path and, more usefully, removes the failure where a cv_bridge
  built against a different OpenCV than the one on PYTHONPATH throws inside
  the callback.
* rospy's buff_size becomes a depth-1 sensor QoS: drop stale frames rather
  than queue them. It destroys ~50% of this stream, and raising it was tried
  and REVERTED because it stalled Gazebo -- see the SENSOR_QOS block below
  before touching it.
"""
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo, Image

from ua_ibvs_sim import gemini305 as G305
from ua_ibvs_sim import sim_config

# DEPTH 1, AND A DEEPER QUEUE WAS TRIED AND REVERTED. READ BEFORE RAISING IT.
#
# The depth-1 profile ("drop stale frames rather than queue them") is a poor
# fit for this topic in principle: `tomato_detector._depth_for` looks the depth
# frame up BY STAMP against the RGB frame it is processing, so a frame dropped
# here is not "stale data avoided" -- it is the PARTNER OF AN RGB FRAME
# destroyed, and the by-stamp lookup can only find what was delivered.
#
# MEASURED 2026-08-22, sampling the raw and perturbed depth topics from one
# process with identical QoS under the full pick_place pipeline:
#     raw depth stream        16 frames
#     perturbed depth stream   8 frames   <- 50% destroyed HERE
#
# RAISING THIS TO 10 FIXED THAT AND BROKE THE SIMULATOR. With depth=10 here and
# on tomato_detector's `~/depth` subscription, `pick_place.launch.py` stalled
# Gazebo outright: gz_ros2_control logged "connected to service!!
# robot_state_publisher asking for robot_description" and never returned, the
# server's main thread sat in futex_wait_queue_me, /clock never ticked, and all
# three controller spawners died FATAL "Could not contact service
# /controller_manager/list_controllers". A/B on the same machine and command:
#     depth=10  -> stalled, 2 of 2 attempts, world never stepped
#     depth=1   -> all three controllers active, RTF 0.146
# `ua_ibvs_sim bringup.launch.py` (which starts neither this node nor the
# detector) was unaffected either way, which is what isolated it.
#
# The suspected mechanism is allocation, not logic: a 640x360 float32 depth
# frame was ~921 kB, so KEEP_LAST(10) makes FastDDS reserve ~10x the
# shared-memory history per endpoint, and that churn during start-up collides
# with gz_ros2_control's blocking robot_description fetch on the SERVER's main
# thread. NOT CONFIRMED -- see TODO below.
#
# AND THE QUEUE WAS NOT THE DOMINANT PROBLEM ANYWAY. Depth arrives a MEASURED
# +264.6 ms after its co-stamped RGB partner (7 of 7 pairs, 166 ms frame
# period), because depth takes this extra hop and RGB does not. The detector
# reads its buffer the instant an image arrives, so the partner is still in the
# future and the skew is always exactly one frame, never zero -- which no queue
# depth can fix. Fix the ORDERING, not the queue.
#
# TODO(unverified): the FastDDS shared-memory allocation mechanism above is
# inferred from the A/B and the thread state, not instrumented. Confirm before
# any future queue change here or in tomato_detector.
SENSOR_QOS = QoSProfile(depth=1,
                        reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


class DepthPerturb(Node):

    def __init__(self):
        super().__init__("depth_perturb")

        params, self.params_sha, _path = sim_config.declare_and_load(self)
        self.declare_parameter("depth_source", "render")
        self.declare_parameter("input_depth_topic", "/gemini305/depth_gt/image_raw")
        self.declare_parameter("input_info_topic", "/gemini305/depth_gt/camera_info")
        self.source = self.get_parameter("depth_source").value
        if self.source not in ("render", "stereo"):
            raise ValueError("depth_source=%r: expected 'render' or 'stereo'"
                             % self.source)
        cfg = params.get("depth_noise", {}) or {}
        seed = int((params.get("episode", {}) or {}).get("seed", 0))
        # The same offset as the ROS 1 node, so a seed reproduces the same
        # noise realisation across the port.
        self.rng = np.random.default_rng(seed + 200003)

        spec = G305.load()
        geo = G305.sim_geometry(spec)
        self.z_min, self.z_max = geo["min_range_m"], geo["max_range_m"]
        d_sigma0, d_kquad = G305.depth_noise_model(spec)
        self.sigma0, sigma0_from = G305.resolve_noise_value(
            cfg.get("sigma0_m", "sensor"), d_sigma0, "sigma0_m")
        self.k_quad, kquad_from = G305.resolve_noise_value(
            cfg.get("k_quad", "sensor"), d_kquad, "k_quad")
        self.enabled = bool(cfg.get("enabled", True))
        self.dropout = float(cfg.get("dropout_prob", 0.0))
        self.quant_mm = float(cfg.get("quantize_mm", 0.0))
        self.pub_16u = bool(cfg.get("publish_16uc1", False))
        # Stereo depth already carries real matching error; see the header.
        self.synthetic = self.enabled and self.source == "render"

        self.last_info = None

        self.pub_depth = self.create_publisher(
            Image, "/gemini305/depth/image_perturbed", 1)
        self.pub_mm = (self.create_publisher(Image, "/gemini305/depth/image_mm", 1)
                       if self.pub_16u else None)
        self.pub_info = self.create_publisher(
            CameraInfo, "/gemini305/depth/camera_info_perturbed", 1)

        in_info = self.get_parameter("input_info_topic").value
        in_depth = self.get_parameter("input_depth_topic").value
        self.create_subscription(CameraInfo, in_info, self._on_info, 1)
        self.create_subscription(Image, in_depth, self._on_depth, SENSOR_QOS)

        self.get_logger().info(
            "[depth] source=%s input=%s seed=%d synthetic_noise=%s "
            "sigma0=%.4f (%s) k_quad=%.4f (%s) dropout=%.3f quant_mm=%.1f "
            "range_gate=[%.3f, %.3f] m (gemini305.yaml)"
            % (self.source, in_depth, seed, self.synthetic, self.sigma0,
               sigma0_from, self.k_quad, kquad_from, self.dropout,
               self.quant_mm, self.z_min, self.z_max))
        if self.enabled and not self.synthetic:
            self.get_logger().info(
                "[depth] depth_source=stereo: the sim_params noise model is "
                "NOT applied; the stereo matcher's own error is the error")

    def _on_info(self, msg):
        self.last_info = msg

    def _on_depth(self, msg):
        if msg.encoding != "32FC1":
            self.get_logger().warn(
                "[depth] encoding is %r, expected '32FC1'; passing the frame "
                "through UNPERTURBED would silently produce a clean-stream "
                "result, so it is dropped instead" % msg.encoding,
                throttle_duration_sec=5.0)
            return

        Z = (np.frombuffer(msg.data, dtype=np.float32)
             .reshape(msg.height, msg.width).copy())
        valid = np.isfinite(Z) & (Z > 0.0)

        if self.synthetic:
            sigma = self.sigma0 + self.k_quad * np.square(Z)
            noise = self.rng.standard_normal(Z.shape).astype(np.float32)
            Z[valid] = Z[valid] + (sigma[valid] * noise[valid]).astype(np.float32)

            if self.dropout > 0.0:
                drop = self.rng.random(Z.shape) < self.dropout
                Z[drop] = np.nan

            if self.quant_mm > 0.0:
                step = self.quant_mm / 1000.0
                Z[valid] = np.round(Z[valid] / step) * step

            Z[valid & (Z <= 0.0)] = np.nan

        # The camera's operating range, in both modes. Applied AFTER the noise
        # so a reading that noise pushes across a limit is lost, as on the
        # device, rather than the limit being judged on the clean value.
        with np.errstate(invalid="ignore"):
            Z[(Z < self.z_min) | (Z > self.z_max)] = np.nan

        out = Image()
        out.header = msg.header
        out.height, out.width = msg.height, msg.width
        out.encoding = "32FC1"
        out.is_bigendian = 0
        out.step = msg.width * 4
        out.data = Z.tobytes()
        self.pub_depth.publish(out)

        if self.pub_mm is not None:
            mm = np.zeros(Z.shape, dtype=np.uint16)
            good = np.isfinite(Z) & (Z > 0.0)
            # 16UC1 saturates at 65.535 m; clip explicitly so the wraparound
            # bug that bit the real driver cannot reappear silently here
            mm[good] = np.clip(Z[good] * 1000.0, 0, 65535).astype(np.uint16)
            msg_mm = Image()
            msg_mm.header = msg.header
            msg_mm.height, msg_mm.width = msg.height, msg.width
            msg_mm.encoding = "16UC1"
            msg_mm.is_bigendian = 0
            msg_mm.step = msg.width * 2
            msg_mm.data = mm.tobytes()
            self.pub_mm.publish(msg_mm)

        if self.last_info is not None:
            info = self.last_info
            info.header = msg.header
            self.pub_info.publish(info)


def main(args=None):
    RT.init(args)
    try:
        node = DepthPerturb()
    except Exception as exc:                             # noqa: BLE001
        print("[depth] fatal: %s" % exc, file=sys.stderr)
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
