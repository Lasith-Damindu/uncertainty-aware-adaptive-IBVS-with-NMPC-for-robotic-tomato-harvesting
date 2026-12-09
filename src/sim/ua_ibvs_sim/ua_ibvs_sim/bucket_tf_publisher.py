#!/usr/bin/env python3
"""
Publish static TF frames for the harvest bucket.

bucket_drop:  where the fruit is released (inside the bucket)
bucket_approach: offset above bucket_drop for the approach trajectory

Both are defined relative to base_link via config/bucket_placement.yaml.
"""
import rclpy
import rclpy.executors
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped
import yaml
import os
from ament_index_python.packages import get_package_share_directory


def load_bucket_config():
    """Load bucket placement config from YAML."""
    try:
        pkg = get_package_share_directory("ua_ibvs_sim")
        path = os.path.join(pkg, "config", "bucket_placement.yaml")
        with open(path) as f:
            return yaml.safe_load(f)["bucket"]
    except Exception as e:
        # Fallback defaults
        return {
            "drop_xyz": [0.1226, -0.2628, 0.020],
            "drop_yaw": 0.0,
            "approach_offset": [0.0, 0.0, 0.15],
            "approach_yaw_offset": 0.0,
        }


def quat_from_yaw(yaw):
    """Return quaternion (x, y, z, w) for yaw rotation."""
    import math
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class BucketTFPublisher(Node):
    def __init__(self):
        super().__init__("bucket_tf_publisher")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("config_file", "")

        cfg = load_bucket_config()
        # Allow override via parameter
        config_file = self.get_parameter("config_file").value
        if config_file and os.path.exists(config_file):
            with open(config_file) as f:
                cfg = yaml.safe_load(f)["bucket"]

        base_frame = self.get_parameter("base_frame").value

        # bucket_drop frame
        drop_xyz = cfg["drop_xyz"]
        drop_yaw = cfg["drop_yaw"]
        q = quat_from_yaw(drop_yaw)

        drop_tf = TransformStamped()
        drop_tf.header.stamp = self.get_clock().now().to_msg()
        drop_tf.header.frame_id = base_frame
        drop_tf.child_frame_id = "bucket_drop"
        drop_tf.transform.translation.x = float(drop_xyz[0])
        drop_tf.transform.translation.y = float(drop_xyz[1])
        drop_tf.transform.translation.z = float(drop_xyz[2])
        drop_tf.transform.rotation.x = q[0]
        drop_tf.transform.rotation.y = q[1]
        drop_tf.transform.rotation.z = q[2]
        drop_tf.transform.rotation.w = q[3]

        # bucket_approach frame (offset from bucket_drop)
        approach_offset = cfg["approach_offset"]
        approach_yaw = drop_yaw + cfg["approach_yaw_offset"]
        q_app = quat_from_yaw(approach_yaw)

        approach_tf = TransformStamped()
        approach_tf.header.stamp = self.get_clock().now().to_msg()
        approach_tf.header.frame_id = "bucket_drop"
        approach_tf.child_frame_id = "bucket_approach"
        approach_tf.transform.translation.x = float(approach_offset[0])
        approach_tf.transform.translation.y = float(approach_offset[1])
        approach_tf.transform.translation.z = float(approach_offset[2])
        approach_tf.transform.rotation.x = q_app[0]
        approach_tf.transform.rotation.y = q_app[1]
        approach_tf.transform.rotation.z = q_app[2]
        approach_tf.transform.rotation.w = q_app[3]

        # Publish as static transforms (latched)
        broadcaster = StaticTransformBroadcaster(self)
        broadcaster.sendTransform([drop_tf, approach_tf])

        self.get_logger().info(
            "bucket TF published: bucket_drop at base_link %s yaw=%.3f, "
            "bucket_approach offset %s yaw=%.3f"
            % (drop_xyz, drop_yaw, approach_offset, approach_yaw))


def main(args=None):
    rclpy.init(args=args)
    node = BucketTFPublisher()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # SIGINT from the launch shuts the context down under spin()
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()