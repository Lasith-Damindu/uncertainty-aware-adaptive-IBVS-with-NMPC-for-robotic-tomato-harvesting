#!/usr/bin/env python3
"""
Arm torque monitor: publishes joint torques with fruit payload.

Computes/reads:
- /arm/joint_torque: current joint efforts from Gazebo (via ros2_control state interface)
- /arm/payload_torque_delta: difference from no-payload baseline (gravity + inertial + Coriolis)
- Flags violations against URDF effort limits

Uses Gazebo joint effort state interface (already available via ros2_control).
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray, String, Bool
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
import numpy as np
import yaml
import os

from ua_ibvs_sim.link_poses import LinkPoseCache


class ArmTorqueMonitor(Node):
    def __init__(self):
        super().__init__("arm_torque_monitor")
        
        pkg = self.get_package_share_directory("ua_ibvs_sim")
        
        self.declare_parameter("physics_config", os.path.join(pkg, "config", "fruit_physics.yaml"))
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("rate", 500.0)  # Match controller_manager update_rate
        
        def p(n):
            return self.get_parameter(n).value
        
        with open(p("physics_config")) as f:
            self.phys = yaml.safe_load(f)["fruit_physics"]
        
        self.torque_limits = self.phys["arm_torque_limits"]
        self.safety_margin = self.torque_limits["safety_margin"]
        
        # Joint order (must match controllers_potato_arm.yaml)
        self.joint_names = ["base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot"]
        self.joint_limits = {k: v for k, v in self.torque_limits.items() if k != "safety_margin"}
        
        # Baseline torques (no payload) - learned during first few seconds
        self.baseline_torques = {j: 0.0 for j in self.joint_names}
        self.baseline_samples = {j: 0 for j in self.joint_names}
        self.baseline_learned = False
        self.baseline_duration = 5.0  # seconds
        self.start_time = self.get_clock().now().nanoseconds * 1e-9
        
        # Current state
        self.current_efforts = {j: 0.0 for j in self.joint_names}
        self.current_positions = {j: 0.0 for j in self.joint_names}
        self.current_velocities = {j: 0.0 for j in self.joint_names}
        
        # Fruit payload info (from fruit_state_machine)
        self.held_fruit = None
        self.fruit_mass = 0.0
        self.fruit_pos = None
        
        # Subscriptions
        qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, p("joint_states_topic"), self._on_joint_states, qos_sensor)
        
        # Fruit state
        from std_msgs.msg import String
        self.create_subscription(String, "/grasp/state", self._on_grasp_state, qos_sensor)
        
        # Publishers
        self.pub_joint_torque = self.create_publisher(Float64MultiArray, "/arm/joint_torque", 10)
        self.pub_payload_delta = self.create_publisher(Float64MultiArray, "/arm/payload_torque_delta", 10)
        self.pub_violations = self.create_publisher(String, "/arm/torque_violations", 10)
        self.pub_baseline_status = self.create_publisher(Bool, "/arm/torque_baseline_ready", 10)
        
        # Timer
        rate = float(p("rate"))
        self.create_timer(1.0 / rate, self._tick)
        
        self.get_logger().info(f"arm_torque_monitor started at {rate} Hz")
    
    def _on_joint_states(self, msg):
        """Cache joint states with efforts."""
        for name, pos, vel, eff in zip(msg.name, msg.position, msg.velocity, msg.effort):
            if name in self.joint_names:
                self.current_positions[name] = pos
                self.current_velocities[name] = vel
                self.current_efforts[name] = eff
    
    def _on_grasp_state(self, msg):
        """Track which fruit is held for payload mass."""
        data = msg.data
        if "holding=" in data:
            for part in data.split():
                if part.startswith("holding="):
                    held = part.split("=")[1]
                    if held != "none":
                        self.held_fruit = held
                        # Get mass from anchor table
                        self._update_fruit_mass(held)
                    else:
                        self.held_fruit = None
                        self.fruit_mass = 0.0
    
    def _update_fruit_mass(self, fruit_name):
        """Look up fruit mass from anchor table."""
        try:
            from ament_index_python.packages import get_package_share_directory
            pkg = get_package_share_directory("ua_ibvs_sim")
            with open(os.path.join(pkg, "config", "fruit_anchors.yaml")) as f:
                anchors = yaml.safe_load(f)["fruit_anchors"]
            idx = int(fruit_name[6:])  # fruit_XX
            if 0 <= idx < len(anchors):
                self.fruit_mass = float(anchors[idx]["mass_kg"])
        except Exception:
            self.fruit_mass = 0.085  # default
    
    def _tick(self):
        sim_time = self.get_clock().now().nanoseconds * 1e-9
        
        # Learn baseline (no payload) during initial period
        if not self.baseline_learned:
            elapsed = sim_time - self.start_time
            if elapsed < self.baseline_duration:
                for j in self.joint_names:
                    self.baseline_torques[j] = (
                        (self.baseline_torques[j] * self.baseline_samples[j] + 
                         self.current_efforts[j]) / (self.baseline_samples[j] + 1))
                    self.baseline_samples[j] += 1
            else:
                self.baseline_learned = True
                self.get_logger().info(f"Torque baseline learned: {self.baseline_torques}")
                self.pub_baseline_status.publish(Bool(data=True))
        
        # Publish joint torques
        torque_msg = Float64MultiArray()
        torque_msg.data = [self.current_efforts[j] for j in self.joint_names]
        self.pub_joint_torque.publish(torque_msg)
        
        # Compute and publish payload delta
        if self.baseline_learned:
            delta_msg = Float64MultiArray()
            delta_msg.data = [self.current_efforts[j] - self.baseline_torques[j] for j in self.joint_names]
            self.pub_payload_delta.publish(delta_msg)
            
            # Check for violations
            violations = []
            for j in self.joint_names:
                limit = self.joint_limits[j]
                warning_limit = limit * self.safety_margin
                effort = abs(self.current_efforts[j])
                if effort > limit:
                    violations.append(f"{j}: {effort:.3f} > {limit:.3f} Nm (LIMIT EXCEEDED)")
                elif effort > warning_limit:
                    violations.append(f"{j}: {effort:.3f} > {warning_limit:.3f} Nm (WARNING)")
            
            if violations:
                self.pub_violations.publish(String(data="; ".join(violations)))


def main(args=None):
    rclpy.init(args=args)
    node = ArmTorqueMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()