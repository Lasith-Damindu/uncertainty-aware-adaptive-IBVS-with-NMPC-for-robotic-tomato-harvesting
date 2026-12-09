#!/usr/bin/env python3
"""
mobile_search_node.py -- Mobile search behavior: move plate first, then search for fruit.

Phase 3 of mobile manipulator project.

This node implements the search behavior:
1. Move plate to next search pose along row
2. Run camera + detector from current plate pose
3. If no fruit detected or none reachable, move to next pose
4. Repeat until row covered or all fruit found

The search order is always: MOVE PLATE FIRST, THEN LOOK.

Uses inverse reachability map to filter fruit candidates.
Keeps persistent fruit map in world frame with Kalman-style association.
"""

import argparse
import os
import sys
import time
import random
import numpy as np
import yaml

# ROS 2 imports
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
from rclpy.duration import Duration
from rclpy.time import Time

from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Vector3
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA, Bool, Float64MultiArray
from sensor_msgs.msg import LaserScan, JointState
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_pose

# Message types
from potato_arm_msgs.msg import PotatoDetectionArray
from ua_ibvs_msgs.msg import FruitArray, Fruit
from std_srvs.srv import Trigger

# Local imports
try:
    from potato_arm_kinematics import arm_kin as K
except ImportError:
    K = None


class FruitTracker:
    """Kalman-style fruit tracker matching visual_servo_control's association logic."""

    def __init__(self, config):
        self.k_v = config.get('k_v', 2.0)
        self.k_r = config.get('k_r', 1.0)
        self.d0 = config.get('d0', 15.0)
        self.kf_meas_px = config.get('kf_meas_px', 3.0)
        self.kf_meas_r_px = config.get('kf_meas_r_px', 2.0)
        self.kf_accel_px_s2 = config.get('kf_accel_px_s2', 400.0)
        self.miss_tolerance = config.get('miss_tolerance', 3)
        self.min_reacquire_time = config.get('min_reacquire_time_s', 2.0)

        self.tracks = {}  # track_id -> track dict
        self.next_track_id = 0
        self.world_to_base = None  # Will be set from TF

    def associate(self, detections, current_time, plate_pose):
        """
        Associate detections with existing tracks.

        Args:
            detections: List of PotatoDetection
            current_time: rclpy Time
            plate_pose: (x, y, yaw) in world frame
        """
        # Convert detections to world frame
        det_world = []
        for det in detections:
            # Detection has table_x_m, table_y_m, table_z_m in base_link frame
            # Need to transform to world using current plate pose
            pos_base = np.array([det.table_x_m, det.table_y_m, det.table_z_m])
            # For now, assume we have world_to_base transform
            # This would need proper TF lookup
            pass

        # Association logic matching visual_servo_control
        # For now, simple distance-based association
        associated = []
        for det in detections:
            best_track = None
            best_score = float('inf')
            for tid, track in self.tracks.items():
                # Predict track position
                dt = (current_time - track['last_update']).nanoseconds * 1e-9
                pred_pos = track['pos'] + track['vel'] * dt
                # Distance in world frame
                dist = np.linalg.norm(pos_world - pred_pos)
                score = dist / (self.d0 + self.k_r * track['radius'] + self.k_v * np.linalg.norm(track['vel']))
                if score < best_score:
                    best_score = score
                    best_track = tid

            if best_track is not None and best_score < 1.0:
                # Update track
                track = self.tracks[best_track]
                track['pos'] = pos_world
                track['vel'] = (pos_world - track['pos']) / max(dt, 1e-6)
                track['radius'] = det.r
                track['last_update'] = current_time
                track['miss_count'] = 0
                associated.append((best_track, det))
            else:
                # New track
                new_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[new_id] = {
                    'pos': pos_world,
                    'vel': np.zeros(3),
                    'radius': det.r,
                    'last_update': current_time,
                    'miss_count': 0,
                    'first_seen': current_time
                }
                associated.append((new_id, det))

        # Increment miss count for unassociated tracks
        for tid, track in self.tracks.items():
            if not any(tid == t for t, _ in associated):
                track['miss_count'] += 1

        # Remove lost tracks
        lost = [tid for tid, track in self.tracks.items() if track['miss_count'] > self.miss_tolerance]
        for tid in lost:
            del self.tracks[tid]

        return associated

    def get_reachable_tracks(self, inverse_map, plate_pose):
        """Filter tracks by reachability from current plate pose."""
        # Use inverse map to check reachability
        reachable = {}
        for tid, track in self.tracks.items():
            fruit_world = track['pos']
            # Check inverse map for this fruit from current plate pose
            # This would query the inverse map
            pass
        return reachable


class MobileSearchNode(Node):
    """Main mobile search behavior node."""

    def __init__(self, config_path):
        super().__init__('mobile_search_node')

        # Load config
        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)['mobile_search']

        # Parameters
        self.seed = self.cfg.get('seed', 42)
        random.seed(self.seed)
        np.random.seed(self.seed)

        # Plate trajectory
        pt = self.cfg['plate_trajectory']
        self.row_dir = np.array(pt['row_direction'])
        self.start_x = pt['start_x']
        self.start_y = pt['start_y']
        self.start_yaw = pt['start_yaw']
        self.step_x = pt['step_x']
        self.pass_y_offsets = pt['pass_y_offsets']
        self.end_x = pt['end_x']

        # Reachability
        reach_cfg = self.cfg['reachability']
        self.use_inverse_map = reach_cfg.get('use_inverse_map', True)
        self.inverse_map_path = reach_cfg.get('inverse_map_path', '/tmp/reachability_inverse.npz')
        self.min_sigma = reach_cfg.get('min_sigma', 0.02)
        self.fallback_max_dist = reach_cfg.get('fallback_max_distance', 0.4)

        # Plate motion
        pm = self.cfg['plate_motion']
        self.max_vel = np.array([pm['max_vel_x'], pm['max_vel_y'], pm['max_vel_yaw']])
        self.max_accel = np.array([pm['max_accel_x'], pm['max_accel_y'], pm['max_accel_yaw']])
        self.arrival_tol = pm['arrival_tol']
        self.settle_time = pm['settle_time_s']

        # Recovery
        rec = self.cfg['recovery']
        self.max_retries = rec['max_retries_per_pose']
        self.retry_offset = rec['retry_offset']
        self.lidar_blocked_dist = rec['lidar_blocked_distance']
        self.joint_limit_retry = rec['joint_limit_retry']

        # Lidar
        lidar_cfg = self.cfg['lidar']
        self.lidar_enabled = lidar_cfg.get('enabled', True)
        self.lidar_topic = lidar_cfg['topic']
        self.safety_dist = lidar_cfg['safety_distance']
        self.check_angle = np.deg2rad(lidar_cfg['check_angle_deg'])
        self.min_obstacle_points = lidar_cfg['min_obstacle_points']

        # Search state
        self.current_pass = 0
        self.current_step = 0
        self.current_pose = np.array([self.start_x, self.start_y, self.start_yaw])
        self.target_pose = None
        self.plate_at_target = False
        self.search_cycles = 0
        self.no_new_fruit_count = 0
        self.last_fruit_count = 0

        # Fruit tracking
        self.tracker = FruitTracker(self.cfg.get('tracking', {}))
        self.fruit_map = {}  # track_id -> {pos, vel, radius, ...}

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publishers
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)

        self.plate_cmd_pub = self.create_publisher(
            Float64MultiArray, '/plate_velocity_controller/commands', 10)
        self.plate_pose_pub = self.create_publisher(PoseStamped, '/mobile_search/target_pose', qos)
        self.marker_pub = self.create_publisher(MarkerArray, '/mobile_search/markers', 10)
        self.stage_pub = self.create_publisher(Header, '/mobile_search/stage', 10)

        # Subscribers
        self.det_sub = self.create_subscription(
            PotatoDetectionArray, '/tomato_detector/detections', self.detection_callback, 10)
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        self.lidar_sub = self.create_subscription(
            LaserScan, self.lidar_topic, self.lidar_callback, 10)

        # Load inverse map if available
        self.inverse_map = None
        if self.use_inverse_map and os.path.exists(self.inverse_map_path):
            self.get_logger().info(f"Loading inverse map from {self.inverse_map_path}")
            self.inverse_map = np.load(self.inverse_map_path, allow_pickle=True)

        # Timers
        self.timer = self.create_timer(0.1, self.main_loop)  # 10 Hz

        # State
        self.plate_joints = None  # [x, y, yaw]
        self.lidar_data = None
        self.latest_detections = None
        self.robot_ready = False

        # State machine
        self.STATE_IDLE = 0
        self.STATE_MOVE_PLATE = 1
        self.STATE_WAIT_SETTLE = 2
        self.STATE_SEARCH = 3
        self.STATE_RECOVERY = 4
        self.STATE_DONE = 5
        self.state = self.STATE_IDLE

        self.get_logger().info("Mobile search node initialized")

    def joint_callback(self, msg):
        """Track plate joint positions."""
        # Find plate joints
        try:
            idx_x = msg.name.index('plate_x')
            idx_y = msg.name.index('plate_y')
            idx_yaw = msg.name.index('plate_yaw')
            self.plate_joints = np.array([msg.position[idx_x], msg.position[idx_y], msg.position[idx_yaw]])
        except ValueError:
            pass

    def lidar_callback(self, msg):
        """Store lidar data for collision checking."""
        self.lidar_data = msg

    def detection_callback(self, msg):
        """Process fruit detections."""
        self.latest_detections = msg

    def get_world_to_base(self):
        """Get transform from world to base_link."""
        try:
            tf = self.tf_buffer.lookup_transform('world', 'base_link', Time())
            return tf
        except TransformException:
            return None

    def is_lidar_blocked(self):
        """Check if lidar detects obstacle in front."""
        if not self.lidar_enabled or self.lidar_data is None:
            return False

        # Check front cone
        angle_min = self.lidar_data.angle_min
        angle_max = self.lidar_data.angle_max
        angle_inc = self.lidar_data.angle_increment

        # Front cone: -check_angle/2 to +check_angle/2 around 0
        center_idx = int(-self.lidar_data.angle_min / self.lidar_data.angle_increment)
        check_range = int(self.check_angle / self.lidar_data.angle_increment)

        start_idx = max(0, center_idx - check_range // 2)
        end_idx = min(len(self.lidar_data.ranges), center_idx + check_range // 2)

        min_dist = float('inf')
        count = 0
        for i in range(start_idx, end_idx):
            r = self.lidar_data.ranges[i]
            if self.lidar_data.range_min < r < self.lidar_data.range_max:
                min_dist = min(min_dist, r)
                if r < self.safety_dist:
                    count += 1

        return count >= self.min_obstacle_points

    def compute_next_pose(self):
        """Compute next search pose along row."""
        pt = self.cfg['plate_trajectory']

        if self.current_pass >= len(self.pass_y_offsets):
            return None  # All passes done

        y_offset = self.pass_y_offsets[self.current_pass]
        target_x = self.start_x + self.current_step * self.step_x

        if target_x > self.end_x:
            # Move to next pass
            self.current_pass += 1
            self.current_step = 0
            if self.current_pass >= len(self.pass_y_offsets):
                return None
            y_offset = self.pass_y_offsets[self.current_pass]
            target_x = self.start_x

        target = np.array([target_x, self.start_y + y_offset, self.start_yaw])
        self.current_step += 1
        return target

    def publish_target_pose(self, target):
        """Publish target pose as PoseStamped."""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.pose.position.x = float(target[0])
        msg.pose.position.y = float(target[1])
        msg.pose.position.z = 0.0
        msg.pose.orientation = self.yaw_to_quaternion(target[2])
        self.plate_pose_pub.publish(msg)

    def yaw_to_quaternion(self, yaw):
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = np.sin(yaw / 2.0)
        q.w = np.cos(yaw / 2.0)
        return q

    def send_plate_velocity(self, vel_x, vel_y, vel_yaw):
        """Send velocity command to plate controller."""
        msg = Float64MultiArray()
        msg.data = [float(vel_x), float(vel_y), float(vel_yaw)]
        self.plate_cmd_pub.publish(msg)

    def move_to_target(self):
        """Move plate towards target using P control."""
        if self.plate_joints is None:
            return False

        error = self.target_pose - self.plate_joints
        # Normalize yaw error
        error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))

        dist = np.linalg.norm(error[:2])
        yaw_error = abs(error[2])

        if dist < self.arrival_tol and yaw_error < 0.02:
            self.send_plate_velocity(0, 0, 0)
            return True

        # P control with velocity limits
        kp = 1.0
        vel = kp * error
        vel = np.clip(vel, -self.max_vel, self.max_vel)
        self.send_plate_velocity(vel[0], vel[1], vel[2])
        return False

    def publish_markers(self):
        """Publish visualization markers."""
        if not self.cfg.get('output', {}).get('publish_markers', True):
            return

        markers = MarkerArray()

        # Target pose marker
        if self.target_pose is not None:
            m = Marker()
            m.header.frame_id = 'world'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'target_pose'
            m.id = 0
            m.type = Marker.ARROW
            m.action = Marker.ADD
            m.pose.position.x = self.target_pose[0]
            m.pose.position.y = self.target_pose[1]
            m.pose.position.z = 0.1
            m.pose.orientation = self.yaw_to_quaternion(self.target_pose[2])
            m.scale = Vector3(x=0.5, y=0.1, z=0.1)
            m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.8)
            markers.markers.append(m)

        # Search path markers
        m = Marker()
        m.header.frame_id = 'world'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'search_path'
        m.id = 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.05
        m.color = ColorRGBA(r=0.0, g=0.0, b=1.0, a=0.5)

        pt = self.cfg['plate_trajectory']
        for pass_idx, y_offset in enumerate(pt['pass_y_offsets']):
            for step in range(int((pt['end_x'] - pt['start_x']) / pt['step_x']) + 1):
                x = pt['start_x'] + step * pt['step_x']
                y = pt['start_y'] + y_offset
                p = Point(x=x, y=y, z=0.05)
                m.points.append(p)

        markers.markers.append(m)
        self.marker_pub.publish(markers)

    def main_loop(self):
        """Main state machine loop."""
        self.publish_markers()

        # Wait for robot to be ready
        if not self.robot_ready:
            if self.plate_joints is not None:
                self.robot_ready = True
                self.get_logger().info("Robot ready, starting search")
            return

        # State machine
        if self.state == self.STATE_IDLE:
            self.target_pose = self.compute_next_pose()
            if self.target_pose is None:
                self.state = self.STATE_DONE
                self.get_logger().info("Search complete")
            else:
                self.get_logger().info(f"Moving to target: {self.target_pose}")
                self.state = self.STATE_MOVE_PLATE
                self.publish_target_pose(self.target_pose)

        elif self.state == self.STATE_MOVE_PLATE:
            # Check for lidar blockage
            if self.is_lidar_blocked():
                self.get_logger().warn("Lidar blocked, entering recovery")
                self.state = self.STATE_RECOVERY
                return

            arrived = self.move_to_target()
            if arrived:
                self.get_logger().info("Arrived at target, settling")
                self.state = self.STATE_WAIT_SETTLE
                self.settle_start = self.get_clock().now()

        elif self.state == self.STATE_WAIT_SETTLE:
            elapsed = (self.get_clock().now() - self.settle_start).nanoseconds * 1e-9
            if elapsed >= self.settle_time:
                self.get_logger().info("Settled, starting search")
                self.state = self.STATE_SEARCH
                self.search_cycles += 1

        elif self.state == self.STATE_SEARCH:
            # Check detections
            if self.latest_detections is not None:
                detections = self.latest_detections.detections
                if len(detections) > 0:
                    self.get_logger().info(f"Found {len(detections)} detections")
                    # TODO: Associate with tracks, check reachability
                    # For now, just log
                    for det in detections:
                        self.get_logger().info(f"  Fruit at base: ({det.table_x_m:.3f}, {det.table_y_m:.3f}, {det.table_z_m:.3f})")
                else:
                    self.get_logger().info("No detections")

                # Check termination
                self.no_new_fruit_count += 1
                if self.no_new_fruit_count >= self.cfg['termination']['no_new_fruit_threshold']:
                    self.get_logger().info("No new fruit for threshold cycles, moving to next pose")
                    self.state = self.STATE_IDLE
                else:
                    self.state = self.STATE_IDLE

        elif self.state == self.STATE_RECOVERY:
            # Simple recovery: back off and retry
            self.get_logger().warn("Recovery: backing off")
            self.send_plate_velocity(-0.1, 0, 0)
            time.sleep(1.0)
            self.send_plate_velocity(0, 0, 0)
            # Retry same target with offset
            if self.target_pose is not None:
                self.target_pose[0] += self.cfg['recovery']['retry_offset']
                self.state = self.STATE_MOVE_PLATE
            else:
                self.state = self.STATE_IDLE

        elif self.state == self.STATE_DONE:
            self.get_logger().info("Search complete")
            self.send_plate_velocity(0, 0, 0)


def main():
    parser = argparse.ArgumentParser(description='Mobile search behavior node')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to mobile_search.yaml config file')
    args = parser.parse_args()

    if args.config is None:
        import ament_index_python.packages
        pkg_share = ament_index_python.packages.get_package_share_directory('ua_mobile_search')
        config_path = os.path.join(pkg_share, 'config', 'mobile_search.yaml')
    else:
        config_path = args.config

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    rclpy.init()
    node = MobileSearchNode(config_path)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()