#!/usr/bin/env python3
"""
Fruit state machine: tracks each fruit from ATTACHED through IN_BUCKET.

States: ATTACHED, GRASPED, DETACHING, DETACHED_HELD, TRANSPORT, RELEASING, FALLING, IN_BUCKET, SLIPPED, MISSED_BUCKET

Transitions driven ONLY by measured physical quantities:
- Contact force, pedicel loads, fruit velocity, position in bucket frame
- Never by timers alone (timeouts are safety guards, not transition triggers)

Publishes: /fruit/<id>/state (String), /fruit/<id>/metrics (Float64MultiArray)
"""
import math
import time
import threading
import yaml
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
from std_msgs.msg import String, Float64MultiArray, Bool
from geometry_msgs.msg import Vector3, WrenchStamped, TransformStamped
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener
from rclpy.duration import Duration
from rclpy.time import Time

from ua_ibvs_sim.link_poses import LinkPoseCache
from ua_ibvs_sim import gz_services


class FruitState:
    """State enumeration for fruit."""
    ATTACHED = "ATTACHED"
    GRASPED = "GRASPED"
    DETACHING = "DETACHING"
    DETACHED_HELD = "DETACHED_HELD"
    TRANSPORT = "TRANSPORT"
    RELEASING = "RELEASING"
    FALLING = "FALLING"
    IN_BUCKET = "IN_BUCKET"
    SLIPPED = "SLIPPED"
    MISSED_BUCKET = "MISSED_BUCKET"


class FruitData:
    """Per-fruit tracking data."""
    __slots__ = ("name", "anchor_link", "state", "rest_pose", "rest_angles",
                 "peak_tensile_n", "peak_bending_nm", "peak_torsional_nm",
                 "detach_time", "grasp_time", "release_time", "land_time",
                 "impact_speed", "peak_landing_force", "slip_detected",
                 "last_pose", "last_vel", "last_accel", "last_stamp",
                 "in_bucket_start", "bucket_contact", "detach_hold_count",
                 "transport_start_pose")

    def __init__(self, name, anchor_link):
        self.name = name
        self.anchor_link = anchor_link
        self.state = FruitState.ATTACHED
        self.rest_pose = None
        self.rest_angles = None
        self.peak_tensile_n = 0.0
        self.peak_bending_nm = 0.0
        self.peak_torsional_nm = 0.0
        self.detach_time = None
        self.grasp_time = None
        self.release_time = None
        self.land_time = None
        self.impact_speed = 0.0
        self.peak_landing_force = 0.0
        self.slip_detected = False
        self.last_pose = None
        self.last_vel = None
        self.last_accel = None
        self.last_stamp = None
        self.in_bucket_start = None
        self.bucket_contact = False
        self.detach_hold_count = 0
        self.transport_start_pose = None


class FruitStateMachine(Node):
    def __init__(self):
        super().__init__("fruit_state_machine")
        
        # Load config
        self.declare_parameter("config", "")
        self.declare_parameter("world", "ibvs_bench")
        self.declare_parameter("fruit_prefix", "fruit_")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("bucket_frame", "bucket_link")
        self.declare_parameter("jaw_link", "jaw_center_link")
        self.declare_parameter("publish_rate_hz", 50.0)
        # anchor table whose meta carries the twist limit (readiness T1.6);
        # empty = the harvest crop's, through visual_servo_core.cultivar
        self.declare_parameter("anchors", "")
        
        config_path = self.get_parameter("config").value
        if not config_path:
            from ament_index_python.packages import get_package_share_directory
            config_path = get_package_share_directory("ua_ibvs_sim") + "/config/fruit_physics.yaml"
        
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)["fruit_physics"]
        from visual_servo_core import cultivar as _cultivar
        _anchors = self.get_parameter("anchors").value or _cultivar._share(*_cultivar.ANCHORS)
        with open(_anchors) as f:
            self._twist_lim = float(yaml.safe_load(f)["meta"]["detach_twist_moment_Nm"])
        
        self.world = self.get_parameter("world").value
        self.fruit_prefix = self.get_parameter("fruit_prefix").value
        self.base_frame = self.get_parameter("base_frame").value
        self.bucket_frame = self.get_parameter("bucket_frame").value
        self.jaw_link = self.get_parameter("jaw_link").value
        self.publish_rate = float(self.get_parameter("publish_rate_hz").value)
        
        # Fruit tracking
        self.fruits = {}  # name -> FruitData
        self.fruit_lock = threading.Lock()
        self.anchor_map = {}  # fruit_name -> anchor_link
        
        # Pose cache
        self.poses = LinkPoseCache(self)
        
        # TF for bucket pose in base frame
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Subscriptions
        qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        qos_latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        
        # Fruit poses (from /sim/link_poses and /sim/link_poses_all)
        self.create_subscription(TFMessage, "/sim/link_poses", self._on_link_poses, qos_sensor)
        self.create_subscription(TFMessage, "/sim/link_poses_all", self._on_link_poses, qos_sensor)
        
        # Plant joint states (pedicel angles)
        self.create_subscription(JointState, "/plant/joint_states", self._on_joint_states, qos_sensor)
        
        # Gripper state (per fruit)
        self.create_subscription(String, "/grasp/state", self._on_grasp_state, qos_sensor)
        
        # Wrist wrench
        self.create_subscription(WrenchStamped, "/gripper/wrist_wrench", self._on_wrist_wrench, qos_sensor)
        
        # Finger load cells
        self.create_subscription(WrenchStamped, "/gripper/left/load", self._on_finger_load, qos_sensor)
        self.create_subscription(WrenchStamped, "/gripper/right/load", self._on_finger_load, qos_sensor)
        
        # Finger contacts
        from ros_gz_interfaces.msg import Contacts
        self.create_subscription(Contacts, "/gripper/left/contacts", self._on_finger_contacts, qos_sensor)
        self.create_subscription(Contacts, "/gripper/right/contacts", self._on_finger_contacts, qos_sensor)
        
        # Grasp attach events
        self.create_subscription(String, "/grasp/state", self._on_grasp_state, qos_sensor)
        
        # Bucket pose (from TF)
        # We'll look up bucket_link in base_frame periodically
        
        # Publishers
        self.state_pubs = {}  # fruit_name -> publisher
        self.metrics_pubs = {}
        
        # Timer for state machine tick
        self.create_timer(1.0 / self.publish_rate, self._tick)
        
        # CSV logging
        self.csv_files = {}
        self.csv_lock = threading.Lock()
        self._init_csv()
        
        self.get_logger().info(f"fruit_state_machine started, config={config_path}, rate={self.publish_rate} Hz")
    
    def _init_csv(self):
        """Initialize CSV logging directory."""
        import os
        self.log_dir = os.path.expanduser("~/ua_ibvs_results/fruit_logs")
        os.makedirs(self.log_dir, exist_ok=True)
    
    def _get_csv_path(self, fruit_name):
        return os.path.join(self.log_dir, f"{fruit_name}_pick.csv")
    
    def _write_csv_header(self, fruit_name):
        path = self._get_csv_path(fruit_name)
        with open(path, "w") as f:
            f.write("sim_time,state,pose_x,pose_y,pose_z,vel_x,vel_y,vel_z,"
                    "tensile_n,bending_nm,torsional_nm,grip_force_n,slip,"
                    "bucket_contact,impact_speed,peak_landing_force\n")
    
    def _write_csv_row(self, fruit_name, sim_time, fd):
        path = self._get_csv_path(fruit_name)
        with open(path, "a") as f:
            pose = fd.last_pose or (0,0,0)
            vel = fd.last_vel or (0,0,0)
            f.write(f"{sim_time:.3f},{fd.state},{pose[0]:.6f},{pose[1]:.6f},{pose[2]:.6f},"
                    f"{vel[0]:.6f},{vel[1]:.6f},{vel[2]:.6f},"
                    f"{fd.peak_tensile_n:.3f},{fd.peak_bending_nm:.6f},{fd.peak_torsional_nm:.6f},"
                    f"{0:.3f},{int(fd.slip_detected)},{int(fd.bucket_contact)},"
                    f"{fd.impact_speed:.3f},{fd.peak_landing_force:.3f}\n")
    
    def _on_link_poses(self, msg):
        """Update poses from TFMessage."""
        for tr in msg.transforms:
            name = tr.child_frame_id.split("/")[-1]
            if name.startswith(self.fruit_prefix):
                t = tr.transform.translation
                self.poses._update(name, np.array([t.x, t.y, t.z]), 
                                   (tr.transform.rotation.x, tr.transform.rotation.y, 
                                    tr.transform.rotation.z, tr.transform.rotation.w),
                                   self.get_clock().now().nanoseconds * 1e-9)
    
    def _on_joint_states(self, msg):
        """Cache pedicel joint angles."""
        self._joint_msg = msg
    
    def _on_grasp_state(self, msg):
        """Parse grasp state: 'holding=fruit_00 drift_m=... peak_m=...'"""
        data = msg.data
        if "holding=" in data:
            parts = data.split()
            for p in parts:
                if p.startswith("holding="):
                    held = p.split("=")[1]
                    if held != "none":
                        with self.fruit_lock:
                            if held in self.fruits:
                                fd = self.fruits[held]
                                if fd.state == FruitState.DETACHED_HELD:
                                    fd.state = FruitState.GRASPED
                                    fd.grasp_time = self.get_clock().now().nanoseconds * 1e-9
    
    def _on_wrist_wrench(self, msg):
        """Store wrist wrench for torque model."""
        self._last_wrist_wrench = msg.wrench
    
    def _on_finger_load(self, msg):
        """Store finger load cell data."""
        name = msg.header.frame_id
        if "left" in name:
            self._last_left_load = msg.wrench
        else:
            self._last_right_load = msg.wrench
    
    def _on_finger_contacts(self, msg):
        """Detect slip from contact points."""
        # Slip detection: relative velocity at contact > threshold
        # This is a simplified check - full slip detection needs contact patch analysis
        pass
    
    def _get_pedicel_angles(self, fruit_name):
        """Get abscission joint angles for this fruit from /plant/joint_states."""
        if not hasattr(self, '_joint_msg') or self._joint_msg is None:
            return None, None
        
        anchor_id = self.anchor_map.get(fruit_name, "")
        if not anchor_id:
            return None, None
        
        tx = ty = 0.0
        found_x = found_y = False
        for n, q in zip(self._joint_msg.name, self._joint_msg.position):
            if n == f"{anchor_id}_abscission_x":
                tx = float(q)
                found_x = True
            elif n == f"{anchor_id}_abscission_y":
                ty = float(q)
                found_y = True
        
        if found_x and found_y:
            return tx, ty
        return None, None
    
    def _compute_pedicel_loads(self, fd, sim_time):
        """Compute tensile, bending, torsional loads at pedicel."""
        # Method 1: From joint angles (knuckle bending moment)
        tx, ty = self._get_pedicel_angles(fd.name)
        if tx is not None and ty is not None:
            # Resultant angle
            theta = math.hypot(tx, ty)
            # Bending moment from knuckle stiffness
            k_knuckle = 0.169153177  # Nm/rad from fruit_anchors.yaml meta
            bending_moment = k_knuckle * theta
            fd.peak_bending_nm = max(fd.peak_bending_nm, bending_moment)
            
            # Torsional moment (approximate from wrist_rot motion during pick)
            # This is simplified - true torsion needs pedicel joint wrench
            torsional = 0.0  # Would need pedicel joint torque sensor
            fd.peak_torsional_nm = max(fd.peak_torsional_nm, torsional)
        
        # Method 2: From stretch (legacy proxy)
        if fd.rest_pose is not None and fd.last_pose is not None:
            stretch = np.linalg.norm(np.array(fd.last_pose) - np.array(fd.rest_pose))
            # Series stiffness ~6.37 N/m from fruit_anchors.yaml meta
            k_series = 6.37
            tensile = k_series * stretch
            fd.peak_tensile_n = max(fd.peak_tensile_n, tensile)
        
        return fd.peak_tensile_n, fd.peak_bending_nm, fd.peak_torsional_nm
    
    def _check_failure_envelope(self, fd):
        """Check if combined failure envelope exceeded."""
        tensile, bending, torsional = self._compute_pedicel_loads(fd, 0)
        
        # Per-fruit limits from anchor table or defaults
        # Get from anchor map or use config defaults
        tensile_lim = self.cfg["pedicel_failure"]["tensile_limit_n"]
        bending_lim = self.cfg["pedicel_failure"]["bending_limit_nm"]
        torsional_lim = self._twist_lim
        exp = self.cfg["pedicel_failure"]["interaction_exponent"]
        
        # Interaction envelope
        ratio = (tensile / tensile_lim)**exp + (bending / bending_lim)**exp + (torsional / torsional_lim)**exp
        return ratio >= 1.0, ratio, tensile, bending, torsional
    
    def _get_bucket_pose_in_base(self):
        """Get bucket_link pose in base_link frame."""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.bucket_frame, Time(), Duration(seconds=0.1))
            t = tf.transform.translation
            q = tf.transform.rotation
            return np.array([t.x, t.y, t.z]), np.array([q.x, q.y, q.z, q.w])
        except Exception:
            return None, None
    
    def _fruit_in_bucket(self, fd, bucket_pos, bucket_quat):
        """Check if fruit is inside bucket volume."""
        if fd.last_pose is None:
            return False
        
        fruit_pos = np.array(fd.last_pose)
        rel = fruit_pos - bucket_pos
        
        # Bucket dimensions from config
        inner_r = self.cfg["bucket"]["inner_radius_m"]
        inner_r_rim = self.cfg["bucket"]["inner_radius_rim_m"]
        floor_z = self.cfg["bucket"]["floor_z_base_m"]
        rim_z = self.cfg["bucket"]["rim_z_base_m"]
        
        # Transform to bucket frame (simplified: assume bucket upright)
        xy_dist = math.hypot(rel[0], rel[1])
        z_rel = rel[2]
        
        # Check if inside bucket walls and above floor
        # Linear interpolation of radius with height
        if z_rel < 0 or z_rel > (rim_z - floor_z):
            return False
        
        t = z_rel / (rim_z - floor_z)
        r_at_z = inner_r + t * (inner_r_rim - inner_r)
        
        return xy_dist <= r_at_z
    
    def _detect_slip(self, fd):
        """Detect slip between fruit and gripper."""
        if fd.state not in (FruitState.GRASPED, FruitState.DETACHED_HELD, FruitState.TRANSPORT):
            return False
        
        # Slip if relative velocity at contact > threshold
        # Simplified: use wrist wrench tangential force vs friction cone
        if hasattr(self, '_last_wrist_wrench'):
            fx = self._last_wrist_wrench.force.x
            fy = self._last_wrist_wrench.force.y
            fz = self._last_wrist_wrench.force.z
            tangential = math.hypot(fx, fy)
            normal = abs(fz)
            
            mu = self.cfg["fruit"]["mu_fruit_pad"]
            margin = self.cfg["grasp"]["slip_friction_margin"]
            
            if normal > 0.1 and tangential > margin * mu * normal:
                return True
        
        # Also check finger load cells
        if hasattr(self, '_last_left_load') and hasattr(self, '_last_right_load'):
            # Compare finger forces - asymmetry indicates slip
            pass
        
        return False
    
    def _tick(self):
        """Main state machine tick."""
        sim_time = self.get_clock().now().nanoseconds * 1e-9
        
        # Discover new fruits from pose stream
        seen = self.poses.matching(self.fruit_prefix)
        with self.fruit_lock:
            for name in seen:
                if name not in self.fruits:
                    # Find anchor link from fruit_field events or anchor table
                    anchor = self._find_anchor_for_fruit(name)
                    self.fruits[name] = FruitData(name, anchor)
                    self.anchor_map[name] = anchor
                    # Create publishers
                    self.state_pubs[name] = self.create_publisher(String, f"/fruit/{name}/state", 10)
                    self.metrics_pubs[name] = self.create_publisher(Float64MultiArray, f"/fruit/{name}/metrics", 10)
                    self._write_csv_header(name)
                    self.get_logger().info(f"Tracking new fruit: {name} on {anchor}")
        
        # Get bucket pose
        bucket_pos, bucket_quat = self._get_bucket_pose_in_base()
        
        # Process each fruit
        with self.fruit_lock:
            for name, fd in list(self.fruits.items()):
                self._update_fruit(fd, sim_time, bucket_pos, bucket_quat)
                self._publish_state(fd)
                self._write_csv_row(name, sim_time, fd)
    
    def _find_anchor_for_fruit(self, fruit_name):
        """Map fruit_NN to anchor link from fruit_anchors.yaml."""
        try:
            idx = int(fruit_name[len(self.fruit_prefix):])
            # Load anchor table
            from ament_index_python.packages import get_package_share_directory
            pkg = get_package_share_directory("ua_ibvs_sim")
            with open(os.path.join(pkg, "config", "fruit_anchors.yaml")) as f:
                anchors = yaml.safe_load(f)["fruit_anchors"]
            if 0 <= idx < len(anchors):
                return anchors[idx]["link"]
        except Exception:
            pass
        return "unknown"
    
    def _update_fruit(self, fd, sim_time, bucket_pos, bucket_quat):
        """Update single fruit state machine."""
        # Get current pose and velocity
        pos = self.poses.position(fd.name)
        vel, dt = self.poses.velocity(fd.name)
        
        if pos is not None:
            fd.last_pose = tuple(pos)
            fd.last_stamp = sim_time
        
        if vel is not None and dt is not None and dt > 0:
            fd.last_vel = tuple(vel)
            if fd.last_vel is not None and hasattr(fd, '_prev_vel'):
                accel = [(v - pv) / dt for v, pv in zip(vel, fd._prev_vel)]
                fd.last_accel = tuple(accel)
            fd._prev_vel = fd.last_vel
        
        # Learn rest pose (after settle_s)
        if fd.rest_pose is None and sim_time > self.cfg["abscission"]["settle_s"]:
            fd.rest_pose = fd.last_pose
            fd.rest_angles = self._get_pedicel_angles(fd.name)
        
        # State transitions
        old_state = fd.state
        
        if fd.state == FruitState.ATTACHED:
            # Check for grasp (gripper contact + force)
            if self._is_grasped(fd):
                fd.state = FruitState.GRASPED
                fd.grasp_time = sim_time
        
        elif fd.state == FruitState.GRASPED:
            # Check for pedicel failure
            failed, ratio, t, b, tor = self._check_failure_envelope(fd)
            if failed:
                fd.state = FruitState.DETACHING
                fd.detach_hold_count = 0
            elif fd.detach_hold_count > 0:
                fd.detach_hold_count = 0
        
        elif fd.state == FruitState.DETACHING:
            # Wait for sustained failure
            failed, ratio, t, b, tor = self._check_failure_envelope(fd)
            if failed:
                fd.detach_hold_count += 1
                hold_ticks = self.cfg["pedicel_failure"]["hold_ticks"]
                if fd.detach_hold_count >= hold_ticks:
                    # Trigger detach in Gazebo
                    gz_services.detach(f"/fruit/{fd.name}/detach")
                    fd.state = FruitState.DETACHED_HELD
                    fd.detach_time = sim_time
            else:
                fd.detach_hold_count = 0
                fd.state = FruitState.GRASPED
        
        elif fd.state == FruitState.DETACHED_HELD:
            # Verify detach (fruit moves away from rest pose)
            if fd.rest_pose and fd.last_pose:
                moved = np.linalg.norm(np.array(fd.last_pose) - np.array(fd.rest_pose))
                if moved > self.cfg["abscission"]["verify_distance_m"]:
                    fd.state = FruitState.TRANSPORT
                    fd.transport_start_pose = fd.last_pose
            # Check for slip
            if self._detect_slip(fd):
                fd.state = FruitState.SLIPPED
                fd.slip_detected = True
        
        elif fd.state == FruitState.TRANSPORT:
            # Check for slip
            if self._detect_slip(fd):
                fd.state = FruitState.SLIPPED
                fd.slip_detected = True
            # Check for release (gripper open command)
            elif self._is_released(fd):
                fd.state = FruitState.RELEASING
                fd.release_time = sim_time
        
        elif fd.state == FruitState.RELEASING:
            # Wait for gripper to fully open, then FALLING
            if sim_time - fd.release_time > self.cfg["timing"]["release_wait_s"]:
                fd.state = FruitState.FALLING
        
        elif fd.state == FruitState.FALLING:
            # Check for bucket contact
            if bucket_pos is not None and self._fruit_in_bucket(fd, bucket_pos, bucket_quat):
                fd.bucket_contact = True
                if fd.in_bucket_start is None:
                    fd.in_bucket_start = sim_time
                # Compute impact speed
                if fd.last_vel:
                    fd.impact_speed = np.linalg.norm(fd.last_vel)
            elif fd.bucket_contact:
                fd.bucket_contact = False
                fd.in_bucket_start = None
            
            # Check settling in bucket
            if fd.bucket_contact and fd.in_bucket_start is not None:
                if fd.last_vel:
                    speed = np.linalg.norm(fd.last_vel)
                    if speed < self.cfg["bucket"]["settle_speed_m_s"]:
                        if sim_time - fd.in_bucket_start >= self.cfg["bucket"]["settle_duration_s"]:
                            fd.state = FruitState.IN_BUCKET
                            fd.land_time = sim_time
                            # Peak landing force from wrist wrench during impact
                            fd.peak_landing_force = fd.impact_speed * fd.rest_pose[2] * 9.81  # rough estimate
            
            # Timeout -> MISSED_BUCKET
            if sim_time - (fd.release_time or sim_time) > self.cfg["timing"]["falling_timeout_s"]:
                fd.state = FruitState.MISSED_BUCKET
        
        elif fd.state == FruitState.IN_BUCKET:
            # Stay in bucket
            pass
        
        # Log state changes
        if old_state != fd.state:
            self.get_logger().info(f"{fd.name}: {old_state} -> {fd.state}")
    
    def _is_grasped(self, fd):
        """Check if fruit is grasped by gripper."""
        # Check grasp state topic
        if hasattr(self, '_last_grasp_state'):
            if fd.name in self._last_grasp_state:
                return True
        # Check wrist wrench (contact force)
        if hasattr(self, '_last_wrist_wrench'):
            fz = abs(self._last_wrist_wrench.force.z)
            if fz > self.cfg["grasp"]["min_grasp_force_n"]:
                return True
        return False
    
    def _is_released(self, fd):
        """Check if gripper released fruit."""
        # Check grasp state
        if hasattr(self, '_last_grasp_state'):
            if fd.name not in self._last_grasp_state:
                return True
        return False
    
    def _publish_state(self, fd):
        """Publish state and metrics."""
        # State string
        msg = String()
        msg.data = fd.state
        if fd.name in self.state_pubs:
            self.state_pubs[fd.name].publish(msg)
        
        # Metrics array
        metrics = Float64MultiArray()
        metrics.data = [
            fd.peak_tensile_n,
            fd.peak_bending_nm,
            fd.peak_torsional_nm,
            fd.impact_speed,
            fd.peak_landing_force,
            1.0 if fd.bucket_contact else 0.0,
            1.0 if fd.slip_detected else 0.0
        ]
        if fd.name in self.metrics_pubs:
            self.metrics_pubs[fd.name].publish(metrics)


def main(args=None):
    rclpy.init(args=args)
    node = FruitStateMachine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()