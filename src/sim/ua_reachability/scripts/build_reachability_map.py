#!/usr/bin/env python3
"""
build_reachability_map.py -- Build arm reachability map and inverse map.

Phase 2 of mobile manipulator project.

This script:
1. Builds a forward reachability map: samples Cartesian voxels in base_link frame,
   runs IK, records reachability, manipulability, and distance to joint limits.
2. Builds an inverse reachability map: for each fruit pose (or grid of fruit poses),
   finds plate poses (x, y, yaw) from which the fruit is reachable with good
   manipulability. Since the plate is holonomic, no path feasibility needed.

Outputs NPZ files and optionally publishes MarkerArray for RViz visualization.

Usage:
    ros2 run ua_reachability build_reachability_map [--config PATH]
"""

import argparse
import os
import sys
import numpy as np
import yaml
from pathlib import Path

# ROS 2 imports
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from std_msgs.msg import ColorRGBA, Header

# Local kinematics
try:
    from potato_arm_kinematics import arm_kin as K
    from potato_arm_kinematics import arm_ticks
except ImportError as e:
    print(f"ERROR: Cannot import potato_arm_kinematics: {e}")
    print("Make sure the workspace is built and sourced.")
    sys.exit(1)


class ReachabilityBuilder(Node):
    """Builds forward and inverse reachability maps."""

    def __init__(self, config_path):
        super().__init__('reachability_builder')

        # Load config
        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)['reachability']

        # Arm parameters
        self.gripper_len = self.cfg.get('gripper_len', K.GRIPPER_LEN_DEFAULT)

        # Workspace grid
        ws = self.cfg['workspace']
        self.ws_x = np.arange(ws['x_min'], ws['x_max'] + ws['resolution']/2, ws['resolution'])
        self.ws_y = np.arange(ws['y_min'], ws['y_max'] + ws['resolution']/2, ws['resolution'])
        self.ws_z = np.arange(ws['z_min'], ws['z_max'] + ws['resolution']/2, ws['resolution'])
        self.resolution = ws['resolution']

        # Joint bounds (planner bounds, not URDF physical limits)
        self.joint_bounds = K.JOINT_BOUNDS.copy()

        # IK parameters
        ik_cfg = self.cfg.get('ik', {})
        self.max_tool_pitch = np.deg2rad(ik_cfg.get('max_tool_pitch_deg', 90))
        self.pitch_samples = ik_cfg.get('pitch_samples', 9)

        # Manipulability threshold
        self.min_sigma = self.cfg.get('manipulability', {}).get('min_sigma', 0.01)

        # Plate workspace for inverse map
        plate = self.cfg.get('plate', {})
        self.plate_x = np.arange(plate['x_min'], plate['x_max'] + plate['resolution']/2, plate['resolution'])
        self.plate_y = np.arange(plate['y_min'], plate['y_max'] + plate['resolution']/2, plate['resolution'])
        self.plate_yaw = np.arange(plate['yaw_min'], plate['yaw_max'] + plate['resolution']/2, plate['resolution'])
        self.plate_resolution = plate.get('resolution', 0.05)

        # Output paths
        out = self.cfg.get('output', {})
        self.forward_map_path = out.get('forward_map_path', '/tmp/reachability_forward.npz')
        self.inverse_map_path = out.get('inverse_map_path', '/tmp/reachability_inverse.npz')
        self._publish_markers = out.get('publish_markers', True)
        self.marker_topic = out.get('marker_topic', '/reachability_markers')

        # Marker publisher
        if self._publish_markers:
            qos = QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.RELIABLE
            )
            self.marker_pub = self.create_publisher(MarkerArray, self.marker_topic, qos)

        self.get_logger().info(f"Workspace: X={len(self.ws_x)}, Y={len(self.ws_y)}, Z={len(self.ws_z)}")
        self.get_logger().info(f"Plate: X={len(self.plate_x)}, Y={len(self.plate_y)}, Yaw={len(self.plate_yaw)}")

    # -------------------------------------------------------------------------
    # Forward reachability map (base_link frame)
    # -------------------------------------------------------------------------
    def build_forward_map(self):
        """Build forward reachability map by sampling Cartesian voxels."""
        self.get_logger().info("Building forward reachability map...")

        reachable = []
        manipulability = []
        dist_to_limits = []
        best_q = []
        positions = []

        # Pre-compute pitch angles to try
        pitch_angles = np.linspace(-self.max_tool_pitch, self.max_tool_pitch, self.pitch_samples)

        total = len(self.ws_x) * len(self.ws_y) * len(self.ws_z)
        count = 0

        for x in self.ws_x:
            for y in self.ws_y:
                for z in self.ws_z:
                    count += 1
                    if count % 10000 == 0:
                        self.get_logger().info(f"Progress: {count}/{total} ({100*count/total:.1f}%)")

                    jaw_pos = np.array([x, y, z])

                    # Try IK at multiple tool pitches
                    best_manip = -1.0
                    best_q_found = None

                    for pitch in pitch_angles:
                        q, info = K.ik(tuple(jaw_pos), pitch, self.gripper_len)
                        if q is not None:
                            # Check joint bounds
                            if self._in_bounds(q):
                                # Compute manipulability
                                J = K.jacob_jaw(q, self.gripper_len)
                                try:
                                    sigma_min = np.min(np.linalg.svd(J, compute_uv=False))
                                    if sigma_min > best_manip:
                                        best_manip = sigma_min
                                        best_q_found = q.copy()
                                except np.linalg.LinAlgError:
                                    pass

                    if best_q_found is not None:
                        reachable.append(1)
                        manipulability.append(best_manip)
                        dist = self._distance_to_limits(best_q_found)
                        dist_to_limits.append(dist)
                        # ik() returns 4 joints (base_z, base_y, shoulder_y, elbow_y)
                        # wrist_rot is separate, assume 0 for reachability
                        best_q_5 = np.zeros(5)
                        best_q_5[:4] = best_q_found
                        best_q.append(best_q_5)
                    else:
                        reachable.append(0)
                        manipulability.append(0.0)
                        dist_to_limits.append(0.0)
                        best_q.append(np.zeros(5))

                    positions.append(jaw_pos)

        # Convert to arrays and reshape
        nx, ny, nz = len(self.ws_x), len(self.ws_y), len(self.ws_z)
        reachable = np.array(reachable, dtype=np.uint8).reshape(nx, ny, nz)
        manipulability = np.array(manipulability, dtype=np.float32).reshape(nx, ny, nz)
        dist_to_limits = np.array(dist_to_limits, dtype=np.float32).reshape(nx, ny, nz)
        best_q = np.array(best_q, dtype=np.float32).reshape(nx, ny, nz, 5)
        positions = np.array(positions, dtype=np.float32).reshape(nx, ny, nz, 3)

        # Save
        np.savez_compressed(
            self.forward_map_path,
            ws_x=self.ws_x, ws_y=self.ws_y, ws_z=self.ws_z,
            resolution=self.resolution,
            reachable=reachable,
            manipulability=manipulability,
            dist_to_limits=dist_to_limits,
            best_q=best_q,
            positions=positions,
            gripper_len=self.gripper_len,
            joint_bounds=self.joint_bounds,
            max_tool_pitch=self.max_tool_pitch,
            pitch_samples=self.pitch_samples,
            min_sigma=self.min_sigma
        )

        self.get_logger().info(f"Forward map saved to {self.forward_map_path}")
        self.get_logger().info(f"Reachable voxels: {reachable.sum()}/{total}")

        return {
            'ws_x': self.ws_x, 'ws_y': self.ws_y, 'ws_z': self.ws_z,
            'resolution': self.resolution,
            'reachable': reachable,
            'manipulability': manipulability,
            'dist_to_limits': dist_to_limits,
            'best_q': best_q,
            'positions': positions
        }

    def _in_bounds(self, q, margin=0.0):
        """Check if joint configuration is within planner bounds."""
        return np.all(q >= self.joint_bounds[:, 0] + margin) and \
               np.all(q <= self.joint_bounds[:, 1] - margin)

    def _distance_to_limits(self, q):
        """Minimum distance to joint bounds (rad)."""
        return float(np.min([
            np.min(q - self.joint_bounds[:, 0]),
            np.min(self.joint_bounds[:, 1] - q)
        ]))

    # -------------------------------------------------------------------------
    # Inverse reachability map (plate frame -> fruit reachability)
    # -------------------------------------------------------------------------
    def build_inverse_map(self, fruit_poses=None):
        """
        Build inverse reachability map.

        For each plate pose (x, y, yaw), compute which fruit poses are reachable
        from that plate pose. Since the plate is holonomic, any pose in range is
        directly commandable.

        Args:
            fruit_poses: Optional list of fruit positions in WORLD frame.
                         If None, uses a grid in the plate workspace.
        """
        self.get_logger().info("Building inverse reachability map...")

        # If no fruit poses given, create a grid in world frame
        if fruit_poses is None:
            # Create a grid of potential fruit positions in world frame
            # This covers the typical workspace of the mobile manipulator
            fruit_x = np.arange(-1.0, 1.5, 0.05)
            fruit_y = np.arange(-1.0, 1.0, 0.05)
            fruit_z = np.arange(0.2, 1.5, 0.05)
            fruit_poses = []
            for x in fruit_x:
                for y in fruit_y:
                    for z in fruit_z:
                        fruit_poses.append(np.array([x, y, z]))
            fruit_poses = np.array(fruit_poses)

        fruit_poses = np.array(fruit_poses)
        self.get_logger().info(f"Checking {len(fruit_poses)} fruit poses against {len(self.plate_x)*len(self.plate_y)*len(self.plate_yaw)} plate poses")

        # Pre-compute: for each fruit pose, find plate poses from which it's reachable
        # Transform fruit pose from world -> plate_top -> base_link
        # plate_top in world: T_world_plate(x_p, y_p, yaw_p)
        # base_link in plate_top: T_plate_base (from arm_mount)
        # jaw in base_link: fkine(q)

        # Arm mount transform (from mobile_plate.yaml)
        arm_mount_xyz = np.array([-0.2, 0.0, 0.025])
        arm_mount_rpy = np.array([0.0, 0.0, 0.0])

        # Pre-compute plate transforms
        plate_transforms = {}
        for x_p in self.plate_x:
            for y_p in self.plate_y:
                for yaw_p in self.plate_yaw:
                    # World -> plate_top transform
                    c, s = np.cos(yaw_p), np.sin(yaw_p)
                    R_wp = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                    t_wp = np.array([x_p, y_p, 0.0])  # plate_base at z=0

                    # plate_top -> base_link (arm mount)
                    # For simplicity, assume plate_top z=0 and arm_mount is relative to plate_top
                    # Actually plate_top has thickness, but we'll use the arm_mount directly
                    # World -> base_link = World -> plate_top -> base_link
                    # where base_link = plate_top + arm_mount

                    # Plate top position in world
                    plate_top_pos = t_wp + np.array([0, 0, 0.025])  # plate top surface
                    # Base link = plate_top + arm_mount (rotated by yaw_p)
                    base_link_pos = plate_top_pos + R_wp @ arm_mount_xyz

                    plate_transforms[(x_p, y_p, yaw_p)] = (base_link_pos, R_wp)

        # For each fruit pose, find reachable plate poses
        reachable_from_plate = {}
        pitch_angles = np.linspace(-self.max_tool_pitch, self.max_tool_pitch, self.pitch_samples)

        for fp_idx, fruit_world in enumerate(fruit_poses):
            if fp_idx % 100 == 0:
                self.get_logger().info(f"Fruit {fp_idx}/{len(fruit_poses)}")

            reachable_plates = []
            for (x_p, y_p, yaw_p), (base_pos, R_wp) in plate_transforms.items():
                # Fruit in base_link frame
                fruit_base = R_wp.T @ (fruit_world - base_pos)

                # Try IK
                best_manip = -1.0
                for pitch in pitch_angles:
                    q, info = K.ik(tuple(fruit_base), pitch, self.gripper_len)
                    if q is not None and self._in_bounds(q):
                        J = K.jacob_jaw(q, self.gripper_len)
                        try:
                            sigma_min = np.min(np.linalg.svd(J, compute_uv=False))
                            if sigma_min > best_manip:
                                best_manip = sigma_min
                        except np.linalg.LinAlgError:
                            pass

                if best_manip >= self.min_sigma:
                    reachable_plates.append({
                        'x': x_p, 'y': y_p, 'yaw': yaw_p,
                        'manipulability': best_manip,
                        'fruit_base': fruit_base
                    })

            if reachable_plates:
                reachable_from_plate[fp_idx] = reachable_plates

        self.get_logger().info(f"Fruit poses with reachable plate poses: {len(reachable_from_plate)}/{len(fruit_poses)}")

        # Save inverse map
        np.savez_compressed(
            self.inverse_map_path,
            plate_x=self.plate_x, plate_y=self.plate_y, plate_yaw=self.plate_yaw,
            plate_resolution=self.plate_resolution,
            fruit_poses=fruit_poses,
            reachable_from_plate=reachable_from_plate,
            min_sigma=self.min_sigma,
            arm_mount_xyz=arm_mount_xyz,
            arm_mount_rpy=arm_mount_rpy
        )

        self.get_logger().info(f"Inverse map saved to {self.inverse_map_path}")
        return reachable_from_plate

    # -------------------------------------------------------------------------
    # Visualization
    # -------------------------------------------------------------------------
    def publish_markers(self, forward_map):
        """Publish reachability map as MarkerArray for RViz."""
        if not self.publish_markers:
            return

        marker_array = MarkerArray()
        reachable = forward_map['reachable']
        manipulability = forward_map['manipulability']
        positions = forward_map['positions']

        nx, ny, nz = reachable.shape
        marker = Marker()
        marker.header.frame_id = "base_link"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "reachability"
        marker.type = Marker.CUBE_LIST
        marker.action = Marker.ADD
        marker.scale = Vector3(x=self.resolution, y=self.resolution, z=self.resolution)
        marker.pose.orientation.w = 1.0

        points = []
        colors = []

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if reachable[i, j, k]:
                        pos = positions[i, j, k]
                        points.append(Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])))
                        # Color by manipulability
                        m = float(manipulability[i, j, k])
                        colors.append(ColorRGBA(r=1.0-m, g=m, b=0.0, a=0.7))

        marker.points = points
        marker.colors = colors
        marker.id = 0

        # Add a second marker for unreachable (optional, low alpha)
        marker2 = Marker()
        marker2.header = marker.header
        marker2.ns = "reachability_unreachable"
        marker2.type = Marker.CUBE_LIST
        marker2.action = Marker.ADD
        marker2.scale = marker.scale
        marker2.pose = marker.pose

        points2 = []
        colors2 = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if not reachable[i, j, k]:
                        pos = positions[i, j, k]
                        points2.append(Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])))
                        colors2.append(ColorRGBA(r=0.5, g=0.5, b=0.5, a=0.1))

        marker2.points = points2
        marker2.colors = colors2
        marker2.id = 1

        marker_array = MarkerArray(markers=[marker, marker2])
        self.marker_pub.publish(marker_array)
        self.get_logger().info(f"Published {len(points)} reachable and {len(points2)} unreachable voxels")


def main():
    parser = argparse.ArgumentParser(description='Build reachability maps for mobile manipulator')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to reachability.yaml config file')
    parser.add_argument('--forward-only', action='store_true',
                        help='Only build forward map, skip inverse map')
    parser.add_argument('--inverse-only', action='store_true',
                        help='Only build inverse map (requires forward map)')
    parser.add_argument('--fruit-poses', type=str, default=None,
                        help='Path to fruit poses YAML for inverse map')
    args = parser.parse_args()

    # Default config path
    if args.config is None:
        # Try to find config in package share
        import ament_index_python.packages
        pkg_share = ament_index_python.packages.get_package_share_directory('ua_reachability')
        config_path = os.path.join(pkg_share, 'config', 'reachability.yaml')
    else:
        config_path = args.config

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    rclpy.init()
    builder = ReachabilityBuilder(config_path)

    try:
        if args.inverse_only:
            # Load fruit poses if provided
            fruit_poses = None
            if args.fruit_poses and os.path.exists(args.fruit_poses):
                with open(args.fruit_poses, 'r') as f:
                    data = yaml.safe_load(f)
                    fruit_poses = data.get('fruit_poses', [])
            builder.build_inverse_map(fruit_poses)
        elif args.forward_only:
            forward_map = builder.build_forward_map()
            if builder.publish_markers:
                builder.publish_markers(forward_map)
        else:
            # Build both
            forward_map = builder.build_forward_map()
            if builder._publish_markers:
                builder.publish_markers(forward_map)
            builder.build_inverse_map()

    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()