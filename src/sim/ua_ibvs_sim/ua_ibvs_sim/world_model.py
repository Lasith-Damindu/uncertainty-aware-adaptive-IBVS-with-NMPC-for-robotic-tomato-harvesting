#!/usr/bin/env python3
"""
World model node for multi-fruit tracking.

Subscribes to tomato_detector's PotatoDetectionArray, transforms detections to
base_link frame, fuses them with persistent tracks using nearest-neighbor with
gating, and publishes FruitArray for the planner.

Parameters:
  - base_frame: frame to publish poses in (default: base_link)
  - gate_distance: max distance for track association (m)
  - track_timeout: time before track is considered lost (s)
  - min_observations: min observations before track is confirmed
  - occlusion_threshold: occlusion > this means fruit is occluded
"""
import collections
import math
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from geometry_msgs.msg import Point, PoseWithCovariance, Quaternion, TransformStamped
from potato_arm_msgs.msg import PotatoDetection, PotatoDetectionArray
from ua_ibvs_msgs.msg import Fruit, FruitArray
from std_msgs.msg import Header
from visual_servo_core import blob_track as T


class WorldModel(Node):
    def __init__(self):
        super().__init__("world_model")

        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("gate_distance", 0.15)  # m
        self.declare_parameter("track_timeout", 5.0)   # s
        self.declare_parameter("min_observations", 3)
        self.declare_parameter("occlusion_threshold", 0.5)
        self.declare_parameter("max_tracks", 50)
        self.declare_parameter("merge_distance", 0.05)  # m

        self.base_frame = self.get_parameter("base_frame").value
        self.gate_distance = float(self.get_parameter("gate_distance").value)
        self.track_timeout = float(self.get_parameter("track_timeout").value)
        self.min_obs = int(self.get_parameter("min_observations").value)
        self.occ_threshold = float(self.get_parameter("occlusion_threshold").value)
        self.max_tracks = int(self.get_parameter("max_tracks").value)
        self.merge_dist = float(self.get_parameter("merge_distance").value)

        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)

        # Tracks: track_id -> track dict
        self.tracks = {}
        self.next_track_id = 1

        self.pub = self.create_publisher(FruitArray, "~/fruits", 1)
        self.create_subscription(PotatoDetectionArray, "~/detections", self.on_detections, 10)

        self.create_timer(1.0, self.publish_fruits)
        self.create_timer(10.0, self.prune_tracks)

        self.get_logger().info(f"world_model: base_frame={self.base_frame}, gate={self.gate_distance}m")

    def on_detections(self, msg: PotatoDetectionArray):
        """Fuse new detections into world model."""
        if not msg.detections:
            return

        # Get transform from camera to base_frame
        try:
            tf = self.tf_buf.lookup_transform(
                self.base_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp),
                Duration(seconds=0.5))
            T_cam_to_base = self._tf_to_matrix(tf)
        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            return

        # Transform each detection to base_frame
        detections = []
        for det in msg.detections:
            if not det.table_frame_valid:
                continue
            p_cam = np.array([det.table_x_m, det.table_y_m, det.table_z_m])
            p_base = T_cam_to_base[:3, :3] @ p_cam + T_cam_to_base[:3, 3]
            detections.append({
                "pos": p_base,
                "confidence": det.confidence,
                "long_axis": det.long_axis_m,
                "short_axis": det.short_axis_m,
                "stamp": msg.header.stamp
            })

        if not detections:
            return

        # Associate with existing tracks (nearest neighbor with gating)
        self._associate(detections, msg.header.stamp)

    def _associate(self, detections, stamp):
        """Nearest-neighbor association with gating."""
        used_tracks = set()

        for det in detections:
            best_track_id = None
            best_dist = float('inf')

            for tid, track in self.tracks.items():
                if tid in used_tracks:
                    continue
                # Only associate with confirmed tracks
                if track["n_obs"] < self.min_obs:
                    continue
                d = np.linalg.norm(det["pos"] - track["pos"])
                if d < self.gate_distance and d < best_dist:
                    best_dist = d
                    best_track_id = tid

            if best_track_id is not None:
                # Update existing track
                track = self.tracks[best_track_id]
                track["pos"] = det["pos"]
                track["confidence"] = det["confidence"]
                track["last_seen"] = stamp
                track["n_obs"] += 1
                used_tracks.add(best_track_id)
            else:
                # Create new track
                if len(self.tracks) >= self.max_tracks:
                    # Remove oldest unconfirmed track
                    oldest = min(self.tracks.items(), key=lambda x: x[1]["created"])
                    if oldest[1]["n_obs"] < self.min_obs:
                        del self.tracks[oldest[0]]
                    else:
                        continue
                tid = self.next_track_id
                self.next_track_id += 1
                self.tracks[tid] = {
                    "pos": det["pos"],
                    "confidence": det["confidence"],
                    "created": stamp,
                    "last_seen": stamp,
                    "n_obs": 1,
                    "n_missed": 0,
                    "ripeness": "unknown",
                    "occlusion": 0.0,
                    "fruit_confidence": det["confidence"]
                }
                used_tracks.add(tid)

        # Increment missed count for unassociated tracks
        for tid, track in self.tracks.items():
            if tid not in used_tracks:
                track["n_missed"] += 1

    def _tf_to_matrix(self, tf: TransformStamped):
        """Convert TransformStamped to 4x4 matrix."""
        t = tf.transform.translation
        q = tf.transform.rotation
        # quaternion to rotation matrix
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
        ])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [t.x, t.y, t.z]
        return T

    def prune_tracks(self):
        """Remove timed-out tracks."""
        now = self.get_clock().now()
        to_remove = []
        for tid, track in self.tracks.items():
            track_stamp = Time.from_msg(track["last_seen"])
            if (now - track_stamp).nanoseconds * 1e-9 > self.track_timeout:
                if track["n_obs"] >= self.min_obs:
                    to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]
            self.get_logger().info(f"world_model: pruned track {tid}")

    def publish_fruits(self):
        """Publish current world model."""
        if not self.tracks:
            return

        msg = FruitArray()
        msg.header = Header(
            stamp=self.get_clock().now().to_msg(),
            frame_id=self.base_frame
        )

        visible = 0
        occluded = 0
        ages = []

        for tid, track in self.tracks.items():
            if track["n_obs"] < self.min_obs:
                continue

            fruit = Fruit()
            fruit.header = Header(
                stamp=self.get_clock().now().to_msg(),
                frame_id=self.base_frame
            )
            fruit.track_id = tid
            fruit.pose_frame_id = self.base_frame

            # Pose
            fruit.pose.pose.position = Point(x=float(track["pos"][0]),
                                              y=float(track["pos"][1]),
                                              z=float(track["pos"][2]))
            fruit.pose.pose.orientation = Quaternion(w=1.0)
            # Simple diagonal covariance
            cov = np.zeros((6, 6))
            np.fill_diagonal(cov, [0.01, 0.01, 0.01, 0.1, 0.1, 0.1])
            fruit.pose.covariance = cov.flatten().tolist()

            # Image features (placeholder - would come from detector)
            fruit.feature_kind = "uvr"
            fruit.s = [0.0, 0.0, 0.0]
            fruit.sigma_s = [1.0, 1.0, 1.0]

            # Range
            fruit.z = float(track["pos"][2])
            fruit.sigma_z = 0.02
            fruit.z_source = 1  # Z_STEREO

            # Confidence
            fruit.confidence = track["fruit_confidence"]
            fruit.c_detector = track["confidence"]
            fruit.c_heatmap = float('nan')
            fruit.c_depth = 1.0
            fruit.c_temporal = min(1.0, track["n_obs"] / 10.0)

            # Provenance
            fruit.predicted = track["n_missed"] > 0
            fruit.n_missed = track["n_missed"]

            # Fruit-specific
            fruit.ripeness = track["ripeness"]
            fruit.occlusion = track["occlusion"]
            fruit.fruit_confidence = track["fruit_confidence"]
            fruit.n_observations = track["n_obs"]
            fruit.last_seen = track["last_seen"]

            msg.fruits.append(fruit)

            if track["occlusion"] > self.occ_threshold:
                occluded += 1
            else:
                visible += 1

            track_stamp = Time.from_msg(track["last_seen"])
            age = (self.get_clock().now() - track_stamp).nanoseconds * 1e-9
            ages.append(age)

        msg.n_tracks_total = len([t for t in self.tracks.values() if t["n_obs"] >= self.min_obs])
        msg.n_fruits_visible = visible
        msg.n_fruits_occluded = occluded
        msg.oldest_track_age_s = max(ages) if ages else 0.0
        msg.newest_track_age_s = min(ages) if ages else 0.0

        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = WorldModel()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()