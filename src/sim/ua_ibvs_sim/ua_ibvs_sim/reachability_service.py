#!/usr/bin/env python3
"""
ROS 2 service node for checking fruit reachability.

Provides: /check_reachable (ua_ibvs_msgs/srv/CheckReachable)

Uses the potato_arm_kinematics closed-form IK to test if a fruit position
in base_link frame is reachable with an approach direction within tolerance.

Parameters:
  - reach_min_m, reach_max_m, reach_z_abs_m: reach shell bounds
  - angle_tol_deg: max approach angle from vertical (deg)
  - gripper_len_m: jaw center distance along tool axis
"""
import rclpy
from rclpy.node import Node
from ua_ibvs_msgs.srv import CheckReachable
from geometry_msgs.msg import Point
import numpy as np
import math

from potato_arm_kinematics import arm_kin as K
from potato_arm_kinematics.arm_ticks import joint_ticks, check_ticks


class ReachabilityService(Node):
    def __init__(self):
        super().__init__("reachability_service")

        # Parameters
        self.declare_parameter("reach_min_m", 0.24)
        self.declare_parameter("reach_max_m", 0.32)
        self.declare_parameter("reach_z_abs_m", 0.06)
        self.declare_parameter("angle_tol_deg", 45.0)
        self.declare_parameter("gripper_len_m", K.GRIPPER_LEN_DEFAULT)

        self.reach_min = float(self.get_parameter("reach_min_m").value)
        self.reach_max = float(self.get_parameter("reach_max_m").value)
        self.reach_z_abs = float(self.get_parameter("reach_z_abs_m").value)
        self.angle_tol = float(self.get_parameter("angle_tol_deg").value)
        self.gripper_len = float(self.get_parameter("gripper_len_m").value)

        # Create service
        self.srv = self.create_service(
            CheckReachable, "check_reachable", self.check_reachable_callback)

        self.get_logger().info(
            f"Reachability service ready: shell r_xy=[{self.reach_min}, {self.reach_max}], "
            f"|dz|<={self.reach_z_abs}, angle_tol={self.angle_tol} deg")

    def check_reachable_callback(self, request, response):
        """Check if fruit position is reachable."""
        pos = np.array([request.fruit_position.x,
                        request.fruit_position.y,
                        request.fruit_position.z])

        # Quick shell test
        r_xy = math.hypot(pos[0], pos[1])
        dz = abs(pos[2])

        shell_ok = (self.reach_min <= r_xy <= self.reach_max) and (dz <= self.reach_z_abs)

        if not shell_ok:
            response.reachable = False
            response.score = 0.0
            response.reason = f"outside reach shell (r_xy={r_xy:.3f}, dz={dz:.3f})"
            response.manipulability = 0.0
            response.approach_angle_deg = 180.0
            return response

        # Try IK with best pitch (closest to vertical)
        q, info = K.ik_best_pitch(pos, self.gripper_len)
        if q is None:
            response.reachable = False
            response.score = 0.0
            response.reason = info.get("reason", "no IK solution")
            response.manipulability = 0.0
            response.approach_angle_deg = 180.0
            return response

        # Check approach direction angle from vertical
        approach = K.tool_axis(q)
        cos_angle = np.clip(np.dot(approach, [0, 0, -1]), -1, 1)
        angle_deg = math.degrees(math.acos(cos_angle))

        # Check approach angle tolerance
        angle_ok = angle_deg <= self.angle_tol

        # Compute manipulability
        J = K.jacob_jaw(q, self.gripper_len)
        if np.linalg.matrix_rank(J) == 3:
            m = float(np.sqrt(np.linalg.det(J @ J.T)))
        else:
            m = 0.0

        # Score combines manipulability (normalized) and angle margin
        # Normalize manipulability: typical range ~0.001-0.1, cap at 0.1
        m_norm = min(m / 0.1, 1.0)
        # Angle margin: 1.0 at vertical, 0.0 at tolerance limit
        angle_margin = max(0.0, 1.0 - angle_deg / self.angle_tol)

        # Combined score (weighted)
        score = 0.6 * m_norm + 0.4 * angle_margin

        response.reachable = angle_ok
        response.score = float(score)
        response.reason = "ok" if angle_ok else f"approach angle {angle_deg:.1f} deg > {self.angle_tol} deg"
        response.manipulability = m
        response.approach_angle_deg = float(angle_deg)

        return response


def main(args=None):
    rclpy.init(args=args)
    node = ReachabilityService()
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