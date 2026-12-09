"""Servo input watchdog and sequencer ownership acknowledgement.

No gains or servo mathematics change. A disabled law relinquishes publishing
after its explicit zero; an enabled law stops on missing/stale input.
"""
import math
from std_msgs.msg import Bool
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from .active_perception import defaults


def install(node):
    node.input_joint_stamp = None
    node.managed_target = node.declare_parameter("managed_target", False).value
    node.input_max_age = node.declare_parameter(
        "input_max_age_s", defaults()["search_data_max_age_s"]).value
    if not math.isfinite(node.input_max_age) or node.input_max_age <= 0:
        raise ValueError("input_max_age_s must be positive")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    node.pub_enabled = node.create_publisher(Bool, "~/enabled", qos)


def stop(node):
    if node.q is not None:
        node.cmd.publish(node.q, node.q, 1/node.rate_hz)
    node.ok_count = 0
    if node.converged:
        node.converged = False
        node.pub_conv.publish(Bool(data=False))


def acknowledge(node):
    if not node.enabled:
        stop(node)
        node.last_ctrl_stamp = None
        node.pub_conv.publish(Bool(data=False))
    node.pub_enabled.publish(Bool(data=node.enabled))


def fresh(node):
    now = node.get_clock().now().nanoseconds*1e-9
    if node.input_joint_stamp is None or not 0 <= now-node.input_joint_stamp <= node.input_max_age:
        stop(node)
        node.get_logger().warning(
            "ibvs: input guard rejected frame: joint state age=%.3f s "
            "(max %.3f)" %
            (float("inf") if node.input_joint_stamp is None
             else now-node.input_joint_stamp, node.input_max_age),
            throttle_duration_sec=5.0)
        return False
    if node.det is None:
        stop(node)
        node.get_logger().warning(
            "ibvs: input guard rejected frame: no target-detection message",
            throttle_duration_sec=5.0)
        return False
    stamp = node.det.header.stamp
    age = now - (stamp.sec+stamp.nanosec*1e-9)
    # T3.6: an empty frame is accepted while the law can hold the target on its
    # prediction (ibvs_node.can_predict_target, bounded by its max age)
    can_predict = getattr(node, "can_predict_target", lambda: False)()
    if not 0 <= age <= node.input_max_age or (not node.det.detections and not can_predict):
        stop(node)
        node.get_logger().warning(
            "ibvs: input guard rejected frame: detection age=%.3f s, "
            "detections=%d (max age %.3f)" %
            (age, len(node.det.detections), node.input_max_age),
            throttle_duration_sec=5.0)
        return False
    return True
