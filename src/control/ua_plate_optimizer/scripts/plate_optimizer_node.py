#!/usr/bin/env python3
"""
plate_optimizer_node.py -- Plate pose optimization for mobile manipulator.

Phase 4 of mobile manipulator project.

This node selects optimal plate poses for picking mapped fruits using a
weighted scoring function:
1. Reachability/manipulability from inverse map
2. Number of fruits reachable from same pose (cluster preference)
3. Plate travel distance (minimize travel)
4. Lidar clearance (safety)
5. Camera visibility (fruit in FOV at IBVS start distance)

Uses greedy nearest-best or small TSP to order stops.
"""

import argparse
import os
import sys
import time
import random
import numpy as np
import yaml
from collections import defaultdict

# ROS 2 imports
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
from rclpy.duration import Duration

from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Vector3, PoseArray
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA, Bool, Float64MultiArray
from sensor_msgs.msg import LaserScan, CameraInfo
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_pose

# Message types
from potato_arm_msgs.msg import PotatoDetectionArray
from ua_ibvs_msgs.msg import FruitArray, Fruit
from std_srvs.srv import Trigger
from std_msgs.msg import String


class PlateOptimizer(Node):
    """Plate pose optimizer for mobile manipulator."""

    def __init__(self, config_path):
        super().__init__('plate_optimizer_node')

        # Load config
        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)['plate_optimizer']

        # Parameters
        self.seed = self.cfg.get('seed', 42)
        random.seed(self.seed)
        np.random.seed(self.seed)

        # Weights
        weights = self.cfg['weights']
        self.w_reach = weights.get('w_reachability', 0.35)
        self.w_cluster = weights.get('w_cluster_size', 0.25)
        self.w_travel = weights.get('w_travel', 0.15)
        self.w_lidar = weights.get('w_lidar_clearance', 0.15)
        self.w_camera = weights.get('w_camera_visibility', 0.10)

        # Normalize weights
        total = self.w_reach + self.w_cluster + self.w_travel + self.w_lidar + self.w_camera
        if total > 0:
            self.w_reach /= total
            self.w_cluster /= total
            self.w_travel /= total
            self.w_lidar /= total
            self.w_camera /= total

        # Plate workspace
        pw = self.cfg['plate_workspace']
        self.plate_x_min = pw['x_min']
        self.plate_x_max = pw['x_max']
        self.plate_y_min = pw['y_min']
        self.plate_y_max = pw['y_max']
        self.plate_yaw_min = pw['yaw_min']
        self.plate_yaw_max = pw['yaw_max']
        self.grid_res = pw['grid_resolution']
        self.yaw_res = pw['yaw_resolution']

        # Reachability
        reach = self.cfg['reachability']
        self.use_inverse_map = reach.get('use_inverse_map', True)
        self.inverse_map_path = reach.get('inverse_map_path', '/tmp/reachability_inverse.npz')
        self.min_sigma = reach.get('min_sigma', 0.02)
        self.fallback_max_dist = reach.get('fallback_max_distance', 0.4)

        # Clustering
        clust = self.cfg['clustering']
        self.max_cluster_dist = clust['max_cluster_distance']
        self.min_cluster_size = clust['min_cluster_size']
        self.bonus_per_fruit = clust.get('bonus_per_fruit', 0.1)

        # Travel
        travel = self.cfg['travel']
        self.yaw_weight = travel.get('yaw_weight', 0.5)

        # Lidar
        lidar_cfg = self.cfg['lidar']
        self.lidar_enabled = lidar_cfg.get('enabled', True)
        self.lidar_topic = lidar_cfg['topic']
        self.safety_dist = lidar_cfg['safety_distance']
        self.check_angle = np.deg2rad(lidar_cfg['check_angle_deg'])
        self.min_obstacle_points = lidar_cfg['min_obstacle_points']
        self.clearance_weight = lidar_cfg.get('clearance_weight', 1.0)

        # Camera visibility
        cam = self.cfg['camera_visibility']
        self.camera_enabled = cam.get('enabled', True)
        self.ibvs_start_dist = cam.get('ibvs_start_distance', 0.35)
        self.hfov = np.deg2rad(cam.get('hfov_deg', 94.0))
        self.vfov = np.deg2rad(cam.get('vfov_deg', 68.0))

        # Optimization
        opt = self.cfg['optimization']
        self.algorithm = opt.get('algorithm', 'greedy')
        self.max_candidates = opt.get('max_candidates_per_fruit', 20)

        # Load inverse map
        self.inverse_map = None
        if self.use_inverse_map and os.path.exists(self.inverse_map_path):
            self.get_logger().info(f"Loading inverse map from {self.inverse_map_path}")
            self.inverse_map = np.load(self.inverse_map_path, allow_pickle=True)
        else:
            self.get_logger().warn("No inverse map found, using fallback distance check")

        # Fruit map (received from mobile_search)
        self.fruit_map = {}  # track_id -> {pos, vel, radius, ...}

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publishers
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)

        self.plan_pub = self.create_publisher(PoseArray, '/plate_optimizer/plan', qos)
        self.marker_pub = self.create_publisher(MarkerArray, '/plate_optimizer/markers', qos)
        self.next_target_pub = self.create_publisher(PoseStamped, '/plate_optimizer/next_target', 10)

        # Subscribers
        self.fruit_sub = self.create_subscription(
            FruitArray, '/mobile_search/fruit_map', self.fruit_map_callback, 10)
        self.lidar_sub = self.create_subscription(
            LaserScan, self.cfg['inputs']['lidar_topic'], self.lidar_callback, 10)
        self.cam_info_sub = self.create_subscription(
            CameraInfo, self.cfg['inputs']['camera_info_topic'], self.cam_info_callback, 10)

        # Timer for optimization (triggered when fruit map updates)
        self.timer = self.create_timer(5.0, self.optimize_callback)

        # State
        self.fruit_map = {}
        self.lidar_data = None
        self.cam_info = None
        self.current_plate_pose = None
        self.optimization_plan = []

        self.get_logger().info("Plate optimizer node initialized")

    def fruit_map_callback(self, msg):
        """Update fruit map from mobile_search."""
        for fruit in msg.fruits:
            track_id = fruit.track_id
            pos = np.array([fruit.pose.position.x, fruit.pose.position.y, fruit.pose.position.z])
            self.fruit_map[track_id] = {
                'pos': pos,
                'radius': fruit.radius,
                'last_update': self.get_clock().now()
            }

    def lidar_callback(self, msg):
        self.lidar_data = msg

    def cam_info_callback(self, msg):
        self.cam_info = msg

    def get_current_plate_pose(self):
        """Get current plate pose from TF."""
        try:
            tf = self.tf_buffer.lookup_transform('world', 'plate_base', Time())
            x = tf.transform.translation.x
            y = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = 2 * np.arctan2(q.z, q.w)
            return np.array([x, y, yaw])
        except TransformException:
            return None

    def generate_candidate_poses(self):
        """Generate candidate plate poses on grid."""
        candidates = []
        x_range = np.arange(self.plate_x_min, self.plate_x_max + self.grid_res/2, self.grid_res)
        y_range = np.arange(self.plate_y_min, self.plate_y_max + self.grid_res/2, self.grid_res)
        yaw_range = np.arange(self.plate_yaw_min, self.plate_yaw_max + self.yaw_res/2, self.yaw_res)

        for x in x_range:
            for y in y_range:
                for yaw in yaw_range:
                    candidates.append(np.array([x, y, yaw]))
        return np.array(candidates)

    def score_candidate(self, candidate, fruit_positions):
        """
        Score a candidate plate pose.

        Returns weighted score (higher is better).
        """
        x, y, yaw = candidate

        # 1. Reachability score
        reach_score = self.compute_reachability_score(candidate, fruit_positions)

        # 2. Cluster score
        cluster_score = self.compute_cluster_score(candidate, fruit_positions)

        # 3. Travel cost (negative - we want to minimize)
        travel_cost = self.compute_travel_cost(candidate)

        # 4. Lidar clearance
        lidar_score = self.compute_lidar_score(candidate)

        # 5. Camera visibility
        camera_score = self.compute_camera_score(candidate, fruit_positions)

        # Weighted sum
        score = (self.w_reach * reach_score +
                 self.w_cluster * cluster_score +
                 self.w_travel * travel_cost +
                 self.w_lidar * lidar_score +
                 self.w_camera * camera_score)

        return {
            'total': score,
            'reach': reach_score,
            'cluster': cluster_score,
            'travel': travel_cost,
            'lidar': lidar_score,
            'camera': camera_score
        }

    def compute_reachability_score(self, candidate, fruit_positions):
        """Score based on how many fruits are reachable with good manipulability."""
        if len(fruit_positions) == 0:
            return 0.0

        if self.inverse_map is not None:
            # Query inverse map for this plate pose
            # Find closest plate pose in inverse map
            plate_x = self.inverse_map['plate_x']
            plate_y = self.inverse_map['plate_y']
            plate_yaw = self.inverse_map['plate_yaw']

            # Find closest indices
            ix = np.argmin(np.abs(plate_x - candidate[0]))
            iy = np.argmin(np.abs(plate_y - candidate[1]))
            iyaw = np.argmin(np.abs(plate_yaw - candidate[2]))

            # Check each fruit
            reachable_count = 0
            total_manip = 0.0
            for fp in fruit_positions:
                # Would need to query inverse map for this fruit
                # Simplified: use fallback
                pass

        # Fallback: distance-based check
        reachable = 0
        for fp in fruit_positions:
            dist = np.linalg.norm(fp - candidate[:2])
            if dist < self.fallback_max_dist:
                reachable += 1

        return reachable / max(len(fruit_positions), 1)

    def compute_cluster_score(self, candidate, fruit_positions):
        """Score based on number of fruits reachable from this pose (clustering)."""
        if len(fruit_positions) == 0:
            return 0.0

        # Count fruits within cluster distance
        cluster_count = 0
        for fp in fruit_positions:
            dist = np.linalg.norm(fp[:2] - candidate[:2])
            if dist < self.max_cluster_dist:
                cluster_count += 1

        # Normalize by total fruits, add bonus
        base_score = cluster_count / max(len(fruit_positions), 1)
        bonus = self.bonus_per_fruit * max(0, cluster_count - 1)
        return min(1.0, base_score + bonus)

    def compute_travel_cost(self, candidate):
        """Travel cost from current plate pose (negative - minimize)."""
        if self.current_plate_pose is None:
            return 0.0

        current = self.current_plate_pose
        dx = candidate[0] - current[0]
        dy = candidate[1] - current[1]
        dyaw = np.arctan2(np.sin(candidate[2] - current[2]), np.cos(candidate[2] - current[2]))

        dist = np.sqrt(dx*dx + dy*dy) + self.yaw_weight * abs(dyaw)
        # Normalize and negate (lower travel = better)
        max_travel = 3.0  # rough max in workspace
        return 1.0 - min(dist / max_travel, 1.0)

    def compute_lidar_score(self, candidate):
        """Score based on lidar clearance at candidate pose."""
        if not self.lidar_enabled or self.lidar_data is None:
            return 0.5  # Neutral if no data

        # For now, return neutral - would need to simulate lidar at candidate pose
        return 0.5

    def compute_camera_score(self, candidate, fruit_positions):
        """Score based on how many fruits are in camera FOV at IBVS start distance."""
        if not self.camera_enabled or len(fruit_positions) == 0:
            return 0.0

        # For each fruit, check if it would be in camera FOV at IBVS start distance
        # Camera is on wrist_rot_link, which is at arm_mount relative to plate_top
        # For simplicity, approximate: fruit should be in front of plate within FOV

        # Plate yaw direction
        yaw = candidate[2]
        forward = np.array([np.cos(yaw), np.sin(yaw)])

        visible_count = 0
        for fp in fruit_positions:
            vec = fp[:2] - candidate[:2]
            dist = np.linalg.norm(vec)
            if dist > 0:
                dir_to_fruit = vec / dist
                # Angle between plate forward and fruit direction
                angle = np.arccos(np.clip(np.dot(forward, dir_to_fruit), -1, 1))
                if angle < self.hfov / 2 and self.ibvs_start_dist * 0.5 < dist < self.ibvs_start_dist * 2:
                    visible_count += 1

        return visible_count / max(len(fruit_positions), 1)

    def optimize(self, fruit_positions):
        """Run optimization to find best sequence of plate poses."""
        if len(fruit_positions) == 0:
            return []

        self.get_logger().info(f"Optimizing for {len(fruit_positions)} fruits")

        # Generate candidates
        candidates = self.generate_candidate_poses()
        self.get_logger().info(f"Generated {len(candidates)} candidate poses")

        # Score all candidates
        scored = []
        for cand in candidates:
            score_info = self.score_candidate(candidate, fruit_positions)
            scored.append((candidate, score_info))

        # Sort by total score
        scored.sort(key=lambda x: x[1]['total'], reverse=True)

        # Greedy selection: pick best, then next best that adds new fruits
        if self.algorithm == 'greedy':
            plan = self.greedy_plan(scored, fruit_positions)
        else:
            plan = self.tsp_plan(scored, fruit_positions)

        self.optimization_plan = plan
        return plan

    def greedy_plan(self, scored_candidates, fruit_positions):
        """Greedy nearest-best: pick best, then next best that covers new fruits."""
        plan = []
        covered = set()
        remaining_fruits = list(range(len(fruit_positions)))

        while remaining_fruits and len(plan) < 20:
            best = None
            best_new = 0

            for candidate, scores in scored_candidates:
                # Find new fruits this candidate covers
                new_fruits = []
                for fp_idx in remaining_fruits:
                    fp = fruit_positions[fp_idx]
                    dist = np.linalg.norm(fp[:2] - candidate[:2])
                    if dist < self.max_cluster_dist:
                        new_fruits.append(fp_idx)

                if len(new_fruits) > best_new:
                    best_new = len(new_fruits)
                    best = (candidate, scores, new_fruits)

            if best is None or best_new == 0:
                break

            plan.append({
                'pose': best[0],
                'scores': best[1],
                'covers': best[2]
            })
            for idx in best[2]:
                covered.add(idx)
                remaining_fruits.remove(idx)

        return plan

    def tsp_plan(self, scored_candidates, fruit_positions):
        """Simple TSP: order selected poses by distance."""
        # For now, use greedy
        return self.greedy_plan(scored_candidates, fruit_positions)

    def publish_plan(self, plan):
        """Publish plan as PoseArray and markers."""
        msg = PoseArray()
        msg.header.frame_id = 'world'
        msg.header.stamp = self.get_clock().now().to_msg()
        for item in plan:
            pose = Pose()
            pose.position.x = float(item['pose'][0])
            pose.position.y = float(item['pose'][1])
            pose.position.z = 0.0
            pose.orientation = self.yaw_to_quaternion(item['pose'][2])
            msg.poses.append(pose)
        self.plan_pub.publish(msg)

        # Markers
        markers = MarkerArray()
        for i, item in enumerate(plan):
            m = Marker()
            m.header.frame_id = 'world'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'optimized_plan'
            m.id = i
            m.type = Marker.ARROW
            m.action = Marker.ADD
            pose = item['pose']
            m.pose.position.x = float(pose[0])
            m.pose.position.y = float(pose[1])
            m.pose.position.z = 0.1
            m.pose.orientation = self.yaw_to_quaternion(pose[2])
            m.scale = Vector3(x=0.5, y=0.1, z=0.1)
            m.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=0.8)
            markers.markers.append(m)
        self.marker_pub.publish(markers)

    def yaw_to_quaternion(self, yaw):
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = np.sin(yaw / 2.0)
        q.w = np.cos(yaw / 2.0)
        return q

    def optimize_callback(self):
        """Periodic optimization callback."""
        if not self.fruit_map:
            return

        # Get current plate pose
        self.current_plate_pose = self.get_current_plate_pose()
        if self.current_plate_pose is None:
            return

        # Get fruit positions from map
        fruit_positions = [info['pos'] for info in self.fruit_map.values()]
        if len(fruit_positions) == 0:
            return

        # Run optimization
        plan = self.optimize(fruit_positions)
        if plan:
            self.publish_plan(plan)
            self.get_logger().info(f"Plan updated: {len(plan)} poses")

            # Publish next target
            next_target = PoseStamped()
            next_target.header.frame_id = 'world'
            next_target.header.stamp = self.get_clock().now().to_msg()
            next_target.pose.position.x = plan[0]['pose'][0]
            next_target.pose.position.y = plan[0]['pose'][1]
            next_target.pose.position.z = 0.0
            next_target.pose.orientation = self.yaw_to_quaternion(plan[0]['pose'][2])
            self.next_target_pub.publish(next_target)


def main():
    parser = argparse.ArgumentParser(description='Plate pose optimizer node')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to plate_optimizer.yaml config file')
    args = parser.parse_args()

    if args.config is None:
        import ament_index_python.packages
        pkg_share = ament_index_python.packages.get_package_share_directory('ua_plate_optimizer')
        config_path = os.path.join(pkg_share, 'config', 'plate_optimizer.yaml')
    else:
        config_path = args.config

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    rclpy.init()
    node = PlateOptimizer(config_path)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()