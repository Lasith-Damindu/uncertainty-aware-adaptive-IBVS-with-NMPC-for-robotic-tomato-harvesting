#!/usr/bin/env python3
"""
mobile_harvest_node.py -- Complete mobile harvesting pipeline.

Phase 5 of mobile manipulator project.

This node orchestrates the complete mobile harvesting pipeline:
SEARCH -> SELECT_POSE -> MOVE_PLATE -> PICK -> DEPOSIT -> DONE

It coordinates:
- ua_mobile_search: find fruit by moving plate
- ua_plate_optimizer: choose optimal plate poses
- visual_servo_control (hybrid/ibvs/pbvs): servo to fruit
- grasp_sequencer: execute pick and place
- home_pose_node: return to home between picks

State machine:
SEARCH -> SELECT_POSE -> MOVE_PLATE -> PICK -> DEPOSIT -> (loop or DONE)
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
from std_msgs.msg import Header, ColorRGBA, Bool, Float64MultiArray, String
from sensor_msgs.msg import LaserScan, CameraInfo, JointState
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_pose

# Message types
from potato_arm_msgs.msg import PotatoDetectionArray
from ua_ibvs_msgs.msg import FruitArray, Fruit
from std_srvs.srv import Trigger
from std_msgs.msg import Empty

# Local kinematics
try:
    from potato_arm_kinematics import arm_kin as K
except ImportError:
    K = None


class MobileHarvestNode(Node):
    """Main mobile harvesting pipeline orchestrator."""

    def __init__(self, config_path):
        super().__init__('mobile_harvest_node')

        # Load config
        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)['mobile_harvest']

        # Seed for reproducibility
        self.seed = self.cfg.get('seed', 42)
        random.seed(self.seed)
        np.random.seed(self.seed)

        # State machine states
        self.STATE_SEARCH = 0
        self.STATE_SELECT_POSE = 1
        self.STATE_MOVE_PLATE = 2
        self.STATE_PICK = 3
        self.STATE_DEPOSIT = 4
        self.STATE_RETURN_HOME = 5
        self.STATE_DONE = 6
        self.STATE_ERROR = 7

        self.state = self.STATE_SEARCH
        self.state_name = {
            self.STATE_SEARCH: "SEARCH",
            self.STATE_SELECT_POSE: "SELECT_POSE",
            self.STATE_MOVE_PLATE: "MOVE_PLATE",
            self.STATE_PICK: "PICK",
            self.STATE_DEPOSIT: "DEPOSIT",
            self.STATE_RETURN_HOME: "RETURN_HOME",
            self.STATE_DONE: "DONE",
            self.STATE_ERROR: "ERROR"
        }

        # Configuration
        self.mode = self.cfg.get('mode', 'autonomous')
        self.base_mode = self.cfg.get('base_mode', 'mobile')
        self.max_picks = self.cfg['pick'].get('max_picks', 4)
        self.harvest_all = self.cfg['pick'].get('harvest_all', True)

        # Pick counters
        self.picks_attempted = 0
        self.picks_succeeded = 0

        # Target fruit for current pick
        self.target_fruit_id = None
        self.target_fruit_pos = None

        # Plate pose tracking
        self.current_plate_pose = None
        self.target_plate_pose = None

        # Sub-components status
        self.search_complete = False
        self.optimization_plan = None
        self.optimization_plan_idx = 0
        self.pick_complete = False
        self.pick_success = False
        self.deposit_complete = False
        self.home_complete = False

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publishers
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)

        self.plate_cmd_pub = self.create_publisher(
            Float64MultiArray, '/plate_velocity_controller/commands', 10)
        self.target_plate_pub = self.create_publisher(PoseStamped, '/mobile_harvest/target_plate_pose', 10)
        self.stage_pub = self.create_publisher(String, '/mobile_harvest/stage', qos)
        self.result_pub = self.create_publisher(String, '/mobile_harvest/result', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/mobile_harvest/markers', 10)

        # Subscribers
        self.fruit_map_sub = self.create_subscription(
            FruitArray, '/mobile_search/fruit_map', self.fruit_map_callback, 10)
        self.search_status_sub = self.create_subscription(
            String, '/mobile_search/status', self.search_status_callback, 10)
        self.optimization_plan_sub = self.create_subscription(
            PoseArray, '/plate_optimizer/plan', self.optimization_plan_callback, 10)
        self.pick_result_sub = self.create_subscription(
            String, '/grasp_sequencer/result', self.pick_result_callback, 10)
        self.home_status_sub = self.create_subscription(
            String, '/home_pose/status', self.home_status_callback, 10)
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        self.lidar_sub = self.create_subscription(
            LaserScan, '/plate/lidar/scan', self.lidar_callback, 10)

        # Clients for triggering sub-components
        self.search_trigger = self.create_client(Trigger, '/mobile_search/trigger')
        self.optimize_trigger = self.create_client(Trigger, '/plate_optimizer/trigger')
        self.pick_trigger = self.create_client(Trigger, '/grasp_sequencer/trigger')
        self.home_trigger = self.create_client(Trigger, '/home_pose/trigger')

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # State
        self.plate_joints = None
        self.lidar_data = None
        self.fruit_map = {}

        # Timers
        self.timer = self.create_timer(0.1, self.main_loop)  # 10 Hz

        self.get_logger().info("Mobile harvest node initialized")

    def joint_callback(self, msg):
        """Track plate joint positions."""
        try:
            idx_x = msg.name.index('plate_x')
            idx_y = msg.name.index('plate_y')
            idx_yaw = msg.name.index('plate_yaw')
            self.current_plate_pose = np.array([msg.position[idx_x], msg.position[idx_y], msg.position[idx_yaw]])
        except ValueError:
            pass

    def lidar_callback(self, msg):
        self.lidar_data = msg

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

    def search_status_callback(self, msg):
        """Track search status."""
        if "complete" in msg.data.lower() or "done" in msg.data.lower():
            self.search_complete = True

    def optimization_plan_callback(self, msg):
        """Receive optimization plan from plate_optimizer."""
        self.optimization_plan = []
        for pose in msg.poses:
            self.optimization_plan.append({
                'x': pose.position.x,
                'y': pose.position.y,
                'yaw': self.quaternion_to_yaw(pose.orientation)
            })
        self.optimization_plan_idx = 0

    def pick_result_callback(self, msg):
        """Receive pick result from grasp_sequencer."""
        if "SUCCESS" in msg.data:
            self.pick_complete = True
            self.pick_success = True
        elif "FAIL" in msg.data:
            self.pick_complete = True
            self.pick_success = False

    def home_status_callback(self, msg):
        """Track home pose status."""
        if "complete" in msg.data.lower() or "reached" in msg.data.lower():
            self.home_complete = True

    def lidar_callback(self, msg):
        self.lidar_data = msg

    def get_current_plate_pose(self):
        """Get current plate pose from TF or joint states."""
        if self.current_plate_pose is not None:
            return self.current_plate_pose

        try:
            tf = self.tf_buffer.lookup_transform('world', 'plate_base', Time())
            x = tf.transform.translation.x
            y = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = 2 * np.arctan2(q.z, q.w)
            return np.array([x, y, yaw])
        except TransformException:
            return self.current_plate_pose or np.array([0.0, 0.0, 0.0])

    def publish_stage(self, stage):
        """Publish current pipeline stage."""
        msg = String()
        msg.data = stage
        self.stage_pub.publish(msg)

    def publish_result(self, result):
        """Publish final result."""
        msg = String()
        msg.data = result
        self.result_pub.publish(msg)

    def yaw_to_quaternion(self, yaw):
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = np.sin(yaw / 2.0)
        q.w = np.cos(yaw / 2.0)
        return q

    def quaternion_to_yaw(self, q):
        return 2 * np.arctan2(q.z, q.w)

    def send_plate_velocity(self, vel_x, vel_y, vel_yaw):
        """Send velocity command to plate controller."""
        msg = Float64MultiArray()
        msg.data = [float(vel_x), float(vel_y), float(vel_yaw)]
        self.plate_cmd_pub.publish(msg)

    def move_plate_to(self, target, timeout=30.0):
        """Move plate to target pose using P control."""
        start_time = time.time()
        rate = self.create_rate(20)

        while rclpy.ok() and time.time() - start_time < timeout:
            current = self.get_current_plate_pose()
            if current is None:
                time.sleep(0.05)
                continue

            error = target - current
            error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))

            dist = np.linalg.norm(error[:2])
            yaw_error = abs(error[2])

            if dist < 0.02 and abs(error[2]) < 0.02:
                self.send_plate_velocity(0, 0, 0)
                return True

            # P control
            kp = 1.0
            vel = kp * error
            vel = np.clip(vel, -1.0, 1.0)
            self.send_plate_velocity(vel[0], vel[1], vel[2])

            rclpy.spin_once(self, timeout_sec=0.05)

        return False

    def main_loop(self):
        """Main state machine loop."""
        # Wait for initial setup
        if not hasattr(self, '_initialized'):
            self.get_logger().info("Waiting for robot to be ready...")
            # Check if plate joints are available
            # This is a simplified check
            self._initialized = True

        # State machine
        if self.state == 0:  # SEARCH
            self.handle_search()
        elif self.state == 1:  # SELECT_POSE
            self.handle_select_pose()
        elif self.state == 2:  # MOVE_PLATE
            self.handle_move_plate()
        elif self.state == 3:  # PICK
            self.handle_pick()
        elif self.state == 4:  # DEPOSIT
            self.handle_deposit()
        elif self.state == 5:  # RETURN_HOME
            self.handle_return_home()
        elif self.state == 6:  # DONE
            self.handle_done()
        elif self.state == 7:  # ERROR
            self.handle_error()

    def handle_search(self):
        """SEARCH state: run mobile search to find fruit."""
        self.publish_stage("SEARCH")

        # Trigger search if not already done
        if not self.search_complete:
            # Check if search has fruit map
            if self.fruit_map and len(self.fruit_map) > 0:
                self.get_logger().info(f"Search found {len(self.fruit_map)} fruits")
                self.search_complete = True
                self.state = 1  # SELECT_POSE
            else:
                # Trigger search if not running
                if self.search_trigger.wait_for_service(timeout_sec=1.0):
                    req = Trigger.Request()
                    self.search_trigger.call_async(req)
                    self.get_logger().info("Triggered mobile search")
            return

        # Search complete, move to select pose
        self.state = 1

    def handle_select_pose(self):
        """SELECT_POSE: choose optimal plate pose from optimizer plan."""
        self.publish_stage("SELECT_POSE")

        # Wait for optimization plan
        if self.optimization_plan and len(self.optimization_plan) > 0:
            self.get_logger().info(f"Received optimization plan with {len(self.optimization_plan)} poses")
            self.state = 2  # MOVE_PLATE
        else:
            # Trigger optimizer
            if self.optimize_trigger.wait_for_service(timeout_sec=1.0):
                req = Trigger.Request()
                self.optimize_trigger.call_async(req)
                self.get_logger().info("Triggered plate optimizer")

    def handle_move_plate(self):
        """MOVE_PLATE: move to next optimized pose."""
        # Get next target from optimization plan
        # For now, pick first fruit and compute pose
        if not self.fruit_map:
            self.get_logger().warn("No fruits in map, returning to search")
            self.state = 0
            return

        # Pick first fruit as target
        target_id = list(self.fruit_map.keys())[0]
        target_info = self.fruit_map[target_id]
        self.target_fruit_id = target_id
        self.target_fruit_pos = target_info['pos']

        # Compute plate pose for this fruit (simplified)
        # In reality, this would come from optimizer
        target = self.compute_plate_pose_for_fruit(target_info['pos'])

        self.get_logger().info(f"Moving plate to target for fruit {target_id}: {target}")

        if self.move_plate_to(target):
            self.get_logger().info("Plate at target, starting pick")
            self.state = 3  # PICK
        else:
            self.get_logger().error("Failed to reach target pose")
            self.state = 7  # ERROR

    def compute_plate_pose_for_fruit(self, fruit_world):
        """Compute plate pose to reach a fruit at world position."""
        # Simple heuristic: position plate so fruit is in reachable workspace
        # Fruit in base_link should be at x=0.2..0.32, y=-0.24..0.24, z=0.38+/-0.06
        # For simplicity, position plate so fruit maps to base_link (0.25, 0, 0.38)
        desired_base = np.array([0.25, 0.0, 0.38])
        # Fruit in world -> need plate_base such that fruit_base = desired_base
        # fruit_base = fruit_world - plate_pos
        # plate_pos = fruit_world - desired_base
        plate_pos = self.target_fruit_pos[:2] - desired_base[:2]
        plate_yaw = 0.0
        return np.array([plate_pos[0], plate_pos[1], plate_yaw])

    def handle_pick(self):
        """PICK: trigger grasp_sequencer to pick the target fruit."""
        if not self.pick_complete:
            if self.pick_trigger.wait_for_service(timeout_sec=1.0):
                req = Trigger.Request()
                self.pick_trigger.call_async(req)
                self.get_logger().info(f"Triggered pick for fruit {self.target_fruit_id}")
            return

        if self.pick_success:
            self.get_logger().info(f"Pick successful for fruit {self.target_fruit_id}")
            self.picks_succeeded += 1
            self.picks_attempted += 1
            self.state = 4  # DEPOSIT
        else:
            self.get_logger().warn(f"Pick failed for fruit {self.target_fruit_id}")
            self.picks_attempted += 1
            # Remove from fruit map and try next
            self.fruit_map.pop(self.target_fruit_id, None)
            self.state = 1  # SELECT_POSE

        # Reset pick flags
        self.pick_complete = False
        self.pick_success = False

    def handle_deposit(self):
        """DEPOSIT: carry fruit to bucket and release."""
        # The grasp_sequencer handles place if place_enabled=true
        # We just wait for it to complete
        # For now, assume sequencer handles it
        self.get_logger().info("Deposit complete (handled by sequencer)")
        self.state = 5  # RETURN_HOME

    def handle_return_home(self):
        """RETURN_HOME: move arm to home pose before next pick."""
        if not self.home_complete:
            if self.home_trigger.wait_for_service(timeout_sec=1.0):
                req = Trigger.Request()
                self.home_trigger.call_async(req)
                self.get_logger().info("Triggered home pose")
            return

        self.home_complete = False

        # Check if we should continue
        if self.picks_succeeded >= self.max_picks or not self.fruit_map:
            self.state = 6  # DONE
        else:
            self.state = 1  # SELECT_POSE

    def handle_done(self):
        """DONE: all picks complete."""
        self.publish_stage("DONE")
        result = f"HARVEST | {self.picks_succeeded} picked, {self.picks_attempted - self.picks_succeeded} failed"
        self.publish_result(result)
        self.get_logger().info(result)

    def handle_error(self):
        """ERROR: something went wrong."""
        self.get_logger().error("Pipeline error, stopping")
        self.send_plate_velocity(0, 0, 0)
        self.publish_result("ERROR")

    def main_loop(self):
        """Main state machine loop."""
        # Wait for robot to be ready
        if not hasattr(self, '_initialized'):
            self._initialized = True
            self.get_logger().info("Mobile harvest pipeline starting")

        # Run current state handler
        if self.state == 0:  # SEARCH
            self.handle_search()
        elif self.state == 1:  # SELECT_POSE
            self.handle_select_pose()
        elif self.state == 2:  # MOVE_PLATE
            self.handle_move_plate()
        elif self.state == 3:  # PICK
            self.handle_pick()
        elif self.state == 4:  # DEPOSIT
            self.handle_deposit()
        elif self.state == 5:  # RETURN_HOME
            self.handle_return_home()
        elif self.state == 6:  # DONE
            self.handle_done()
        elif self.state == 7:  # ERROR
            self.handle_error()


def main():
    parser = argparse.ArgumentParser(description='Complete mobile harvesting pipeline')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to mobile_harvest.yaml config file')
    args = parser.parse_args()

    if args.config is None:
        import ament_index_python.packages
        pkg_share = ament_index_python.packages.get_package_share_directory('ua_mobile_harvest')
        config_path = os.path.join(pkg_share, 'config', 'mobile_harvest.yaml')
    else:
        config_path = args.config

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    rclpy.init()
    node = MobileHarvestNode(config_path)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()