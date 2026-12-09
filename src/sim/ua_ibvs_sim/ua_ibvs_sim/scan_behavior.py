#!/usr/bin/env python3
"""
Scan behavior node for multi-fruit perception.

Moves the camera through a sequence of parameterized scan poses to cover the
whole truss, then fuses detections into the world model.

Usage: ros2 run ua_ibvs_sim scan_behavior --ros-args -p scan_poses:="[[...], [...]]"
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, PoseArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from std_msgs.msg import Bool
import yaml
import os
from ament_index_python.packages import get_package_share_directory


class ScanBehavior(Node):
    def __init__(self):
        super().__init__("scan_behavior")

        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("scan_poses_file", "")  # YAML file with scan poses
        self.declare_parameter("scan_poses", [])       # Inline: list of [x,y,z,qx,qy,qz,qw] or joint angles
        self.declare_parameter("dwell_time", 2.0)      # seconds at each pose
        self.declare_parameter("travel_time", 3.0)     # seconds between poses
        self.declare_parameter("loop", False)          # loop continuously
        self.declare_parameter("use_joint_angles", True)  # poses are joint angles vs cartesian

        self.base_frame = self.get_parameter("base_frame").value
        self.dwell_time = float(self.get_parameter("dwell_time").value)
        self.travel_time = float(self.get_parameter("travel_time").value)
        self.loop = bool(self.get_parameter("loop").value)
        self.use_joint = bool(self.get_parameter("use_joint_angles").value)

        # Load scan poses
        scan_poses_file = self.get_parameter("scan_poses_file").value
        scan_poses_param = self.get_parameter("scan_poses").value

        if scan_poses_file and os.path.exists(scan_poses_file):
            with open(scan_poses_file) as f:
                data = yaml.safe_load(f)
            self.scan_poses = data.get("scan_poses", [])
            self.get_logger().info(f"Loaded {len(self.scan_poses)} scan poses from {scan_poses_file}")
        elif scan_poses_param:
            self.scan_poses = scan_poses_param
            self.get_logger().info(f"Using {len(self.scan_poses)} scan poses from parameter")
        else:
            # Default: home + a few offset poses
            self.scan_poses = self._default_scan_poses()
            self.get_logger().info(f"Using {len(self.scan_poses)} default scan poses")

        if not self.scan_poses:
            self.get_logger().error("No scan poses defined!")
            return

        # Action client for joint trajectory
        self._traj_client = ActionClient(self, FollowJointTrajectory, "/arm_velocity_controller/follow_joint_trajectory")
        self._joint_names = ["base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot"]

        self.current_pose_idx = 0
        self.state = "IDLE"
        self._timer = None

        # Publisher for scan state
        self.pub_state = self.create_publisher(Bool, "~/scan_complete", 1)
        self.pub_pose = self.create_publisher(PoseArray, "~/scan_poses", 1)

        # Wait for action server
        self.get_logger().info("Waiting for FollowJointTrajectory action server...")
        self._traj_client.wait_for_server()
        self.get_logger().info("Scan behavior ready")

    def _default_scan_poses(self):
        """Default scan poses for truss coverage (joint angles in radians)."""
        # Home pose + variations to cover truss
        return [
            [0.0, -2.0995, 2.7322, 1.3708, 0.0],      # home
            [0.3, -2.0, 2.5, 1.2, 0.0],               # left
            [-0.3, -2.0, 2.5, 1.2, 0.0],              # right
            [0.0, -1.8, 2.3, 1.0, 0.0],               # up
            [0.0, -2.3, 2.9, 1.5, 0.0],               # down
        ]

    def start_scan(self):
        """Start the scan sequence."""
        if self.state != "IDLE":
            return
        self.state = "SCANNING"
        self.current_pose_idx = 0
        self.get_logger().info(f"Starting scan with {len(self.scan_poses)} poses")
        self._move_to_next_pose()

    def _move_to_next_pose(self):
        """Move to the next scan pose."""
        if self.current_pose_idx >= len(self.scan_poses):
            if self.loop:
                self.current_pose_idx = 0
            else:
                self.state = "COMPLETE"
                self.pub_state.publish(Bool(data=True))
                self.get_logger().info("Scan complete")
                return

        pose = self.scan_poses[self.current_pose_idx]
        self.get_logger().info(f"Moving to scan pose {self.current_pose_idx + 1}/{len(self.scan_poses)}")

        if self.use_joint:
            self._move_joint(pose)
        else:
            self._move_cartesian(pose)

    def _move_joint(self, joint_angles):
        """Send joint trajectory goal."""
        if len(joint_angles) != len(self._joint_names):
            self.get_logger().error(f"Expected {len(self._joint_names)} joint angles, got {len(joint_angles)}")
            self._schedule_next()
            return

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self._joint_names

        # Current position (assume we're at the previous pose or home)
        point = JointTrajectoryPoint()
        point.positions = [float(a) for a in joint_angles]
        point.time_from_start = Duration(seconds=self.travel_time).to_msg()
        goal.trajectory.points = [point]

        future = self._traj_client.send_goal_async(goal)
        future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Trajectory goal rejected")
            self._schedule_next()
            return

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_trajectory_complete)

    def _on_trajectory_complete(self, future):
        result = future.result().result
        if result.error_code != 0:
            self.get_logger().warn(f"Trajectory failed with error {result.error_code}")
        else:
            self.get_logger().info(f"Arrived at scan pose {self.current_pose_idx + 1}")

        # Dwell at this pose
        self._timer = self.create_timer(self.dwell_time, self._dwell_complete)

    def _dwell_complete(self):
        self._timer.cancel()
        self.current_pose_idx += 1
        self._move_to_next_pose()

    def _schedule_next(self):
        """Schedule next pose after a short delay."""
        self._timer = self.create_timer(1.0, lambda: (self._timer.cancel(), self._move_to_next_pose()))


def main(args=None):
    rclpy.init(args=args)
    node = ScanBehavior()
    try:
        if node.scan_poses:
            node.start_scan()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()