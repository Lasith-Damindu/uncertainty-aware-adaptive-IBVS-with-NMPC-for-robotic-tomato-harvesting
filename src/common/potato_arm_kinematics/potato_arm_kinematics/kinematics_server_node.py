#!/usr/bin/env python3
"""ROS 2 service wrapper around potato_arm_kinematics' closed-form IK and
trajectory planner (ported from arm_kin.py). This is the only node in the
workspace that should compute joint targets from a Cartesian jaw position --
everything downstream (the archived potato_arm_control, the grasp
orchestrator) treats it as the source of truth precisely because it refuses
unreachable targets instead of guessing.

Services:
    ~/compute_ik       potato_arm_msgs/srv/ComputeIK
    ~/plan_trajectory  potato_arm_msgs/srv/PlanTrajectory

ROS 2 port note (docs/migration/ROS2_PORT.md M-04): rclpy service callbacks
take (request, response) and must RETURN the response object; the ROS 1
handlers built their own *Response. The maths in arm_kin is untouched -- it
never imported rospy.
"""
import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from potato_arm_msgs.srv import ComputeIK, PlanTrajectory
from potato_arm_kinematics import arm_kin
from potato_arm_kinematics.arm_ticks import describe_offenders

# Wrist pivot -> jaw centre along the tool axis, measured from the CAD
# (the original YFRobot model.dae, preserved in git history). The old 0.050
# (potato_grasp_real.py's GRIPPER_LEN) is not physical for this claw: the CAD
# puts the claw pivot at 0.133 m and the fingertips at 0.207 m from the wrist
# axis.
DEFAULT_GRIPPER_LEN = arm_kin.GRIPPER_LEN_DEFAULT


class KinematicsServer(Node):
    def __init__(self):
        super().__init__("potato_arm_kinematics_server")

        self._ik_srv = self.create_service(
            ComputeIK, "~/compute_ik", self.handle_compute_ik)
        self._plan_srv = self.create_service(
            PlanTrajectory, "~/plan_trajectory", self.handle_plan_trajectory)

        self.get_logger().info(
            "potato_arm_kinematics_server ready: %s, %s"
            % (self._ik_srv.srv_name, self._plan_srv.srv_name))

    # -- ~/compute_ik ------------------------------------------------------
    def handle_compute_ik(self, req, resp):
        gl = req.gripper_len if req.gripper_len > 0 else DEFAULT_GRIPPER_LEN
        jaw = (req.jaw_xyz.x, req.jaw_xyz.y, req.jaw_xyz.z)

        if req.best_pitch:
            q, info = arm_kin.ik_best_pitch(jaw, gl)
        else:
            q, info = arm_kin.ik(jaw, req.tool_pitch, gl)

        if q is None:
            resp.success = False
            resp.message = info["reason"]
            self.get_logger().warn(
                "compute_ik refused jaw=%s: %s" % (jaw, info["reason"]))
            return resp

        resp.success = True
        resp.q = [float(v) for v in q]
        resp.achieved_pitch_deg = float(info.get("pitch_deg", math.degrees(
            req.tool_pitch if not req.best_pitch else 0.0)))
        resp.off_vertical_deg = float(info.get("off_vertical_deg", 0.0))
        resp.message = info["reason"]
        return resp

    # -- ~/plan_trajectory -------------------------------------------------
    def handle_plan_trajectory(self, req, resp):
        if len(req.waypoints_flat) % 4 != 0 or len(req.waypoints_flat) < 8:
            resp.ok = False
            self.get_logger().error(
                "plan_trajectory: waypoints_flat must hold >=2 waypoints of 4 "
                "values each (got %d values)" % len(req.waypoints_flat))
            return resp

        waypoints = np.reshape(np.asarray(req.waypoints_flat, dtype=float), (-1, 4))
        vmax = req.vmax if req.vmax > 0 else 0.6
        rate_hz = req.rate_hz if req.rate_hz > 0 else 10.0
        gl = req.gripper_len if req.gripper_len > 0 else DEFAULT_GRIPPER_LEN
        dwell = list(req.dwell) if len(req.dwell) else None

        traj, total_s, _durations = arm_kin.plan(waypoints, vmax, rate_hz, dwell)
        rep = arm_kin.validate(traj, gl)

        jt = JointTrajectory()
        jt.header.stamp = self.get_clock().now().to_msg()
        jt.joint_names = list(arm_kin.JOINT_NAMES)  # [base_z, base_x, shoulder_x, elbow_x]
        dt = 1.0 / rate_hz
        for k, q in enumerate(traj):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.time_from_start = Duration(seconds=(k + 1) * dt).to_msg()
            jt.points.append(pt)

        resp.ok = rep["ok"]
        resp.trajectory = jt
        resp.total_seconds = float(total_s)
        resp.limit_violations = [
            "%d %s %.1fdeg" % (k, name, deg) for k, name, deg in rep["limit_violations"]]
        resp.tick_violations = [
            "%d %s" % (k, describe_offenders(bad)) for k, bad in rep["tick_violations"]]

        if not resp.ok:
            self.get_logger().warn(
                "plan_trajectory: %d limit violation(s), %d tick violation(s) "
                "-- see response for detail"
                % (len(resp.limit_violations), len(resp.tick_violations)))
        return resp


def main(args=None):
    rclpy.init(args=args)
    node = KinematicsServer()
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
