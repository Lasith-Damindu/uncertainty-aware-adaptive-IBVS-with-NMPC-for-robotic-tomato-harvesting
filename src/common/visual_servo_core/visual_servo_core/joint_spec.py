#!/usr/bin/env python3
"""Which joints this arm has, in the order its controller expects them.

WHY THIS EXISTS (DESIGN_DECISIONS D-16, Option B, phase 2)
==========================================================
`vs_common.JOINT_ORDER` is a module constant naming the potato_arm's five
joints. Every node in the servo and grasp stack indexes `/joint_states` by it,
so an arm publishing other names is refused on every message for the life of
the run -- MEASURED 2026-08-22 on `arm:=generic6r`: the scene came up, all
controllers reached `active`, and three nodes then waited forever having logged
nothing. D-16 records the decision to derive the vocabulary at runtime instead.

THE SOURCE OF TRUTH IS THE CONTROLLER, NOT THE URDF, AND THAT IS DELIBERATE.
`check_sim.py` already established this (see its header, which cites D-16): the
joint list is read from the **arm controller's own `joints` parameter**. The
URDF would also yield names, but it would NOT yield the order the controller
expects its command vector in, and `Float64MultiArray` carries no names -- only
a bare list of numbers. A permuted command vector is not a crash: it drives the
wrong joint at a plausible rate and looks like a tuning problem. Reading the
list from the controller that will receive the command removes that class of
error by construction.

The URDF is still read, for LIMITS only, keyed BY NAME so order cannot matter.

WHAT REFUSES, AND HOW LOUDLY. A node that cannot resolve its joints must not
guess and must not spin silently. `resolve()` raises; callers turn that into
one FATAL and exit, or into a single throttled warning -- never a per-message
log. See `vs_common.joint_vocabulary_error` for the message the per-message
guard uses once the expected list is known.
"""
import time
import xml.etree.ElementTree as ET

import numpy as np

#: The potato_arm's five joints, in the order every existing result used.
#: KEPT AS A FALLBACK AND A REGRESSION ORACLE, not as the operative list:
#: phase 2 of D-16 asserts that resolving `arm:=potato_arm` from the live
#: controller reproduces exactly this, which is what proves the change did not
#: silently reorder the command vector.
POTATO_ARM_JOINTS = ["base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot"]

#: Controller whose `joints` parameter defines the arm group. The gripper is a
#: separate controller and is deliberately NOT part of this list -- the servo
#: laws drive the arm, never the jaw.
DEFAULT_ARM_CONTROLLER = "arm_velocity_controller"


class JointsUnresolved(RuntimeError):
    """Raised when the arm's joint vocabulary cannot be established.

    Carries the full diagnosis, because the caller's job is to print it once
    and stop, not to summarise it.
    """


def parse_urdf_limits(urdf_xml, names):
    """(lower, upper) per joint in `names`, read from a URDF string.

    KEYED BY NAME, never by position, so the URDF's declaration order is
    irrelevant and cannot permute anything.

    A joint the URDF does not bound (continuous, or absent) comes back as
    (-inf, +inf) rather than a guess: a fabricated limit is a silent clamp, and
    a clamp the operator did not ask for is indistinguishable from a servo that
    cannot reach.
    """
    try:
        root = ET.fromstring(urdf_xml)
    except ET.ParseError as exc:
        raise JointsUnresolved(
            "robot_description is not parseable XML: %s" % exc) from exc

    found = {}
    for j in root.iter("joint"):
        n = j.get("name")
        if n is None:
            continue
        lim = j.find("limit")
        if lim is None:
            continue
        lo, hi = lim.get("lower"), lim.get("upper")
        if lo is None or hi is None:
            continue
        try:
            found[n] = (float(lo), float(hi))
        except ValueError:
            continue

    out = []
    for n in names:
        out.append(found.get(n, (-np.inf, np.inf)))
    return np.array(out, dtype=float)


def resolve(node, controller=DEFAULT_ARM_CONTROLLER, timeout_s=10.0,
            description_topic="/robot_description"):
    """(joint_names, limits) for the arm this node is driving.

    `node` is a live rclpy Node. Imports happen inside so this module stays
    importable without ROS -- `visual_servo_core` is the ROS-FREE package and
    `parse_urdf_limits` above must remain callable in a plain pytest.

    Raises JointsUnresolved with the full diagnosis; it never returns a guess.
    """
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy)
    from std_msgs.msg import String

    # ---- 1. the joint list, from the controller that will receive commands
    srv = "/%s/get_parameters" % controller
    cli = node.create_client(GetParameters, srv)
    if not cli.wait_for_service(timeout_sec=timeout_s):
        raise JointsUnresolved(
            "cannot resolve this arm's joints: %s did not appear within "
            "%.0f s.\nThe joint vocabulary is read from the arm controller's "
            "own `joints` parameter (D-16), because a Float64MultiArray "
            "command carries no names and the ORDER must be the controller's. "
            "Without it this node would have to guess, and a permuted command "
            "vector drives the wrong joint at a plausible rate.\n"
            "Check that the controller is spawned and `active`: "
            "ros2 control list_controllers" % (srv, timeout_s))

    fut = cli.call_async(GetParameters.Request(names=["joints"]))
    rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout_s)
    res = fut.result()
    if res is None or not res.values:
        raise JointsUnresolved(
            "%s answered nothing for `joints` within %.0f s." % (srv, timeout_s))
    names = list(res.values[0].string_array_value)
    if not names:
        raise JointsUnresolved(
            "%s has no `joints` parameter set. It is declared in the "
            "controller YAML (config/controllers_potato_arm.yaml for "
            "arm:=potato_arm, config/controllers.yaml for arm:=generic6r); an "
            "empty list here means the YAML the simulator loaded is not the "
            "one you think it is." % controller)

    # ---- 2. the limits, from the URDF, BY NAME
    got = {}

    def _on_desc(m):
        got["xml"] = m.data

    # robot_state_publisher latches /robot_description, so a subscriber that
    # connects later needs TRANSIENT_LOCAL to receive the retained sample --
    # the same trap that left residual_policy_node waiting forever on
    # camera_info_used. Both durabilities are created for the same reason.
    node.create_subscription(String, description_topic, _on_desc, 1)
    node.create_subscription(
        String, description_topic, _on_desc,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                   reliability=ReliabilityPolicy.RELIABLE))
    # This is a startup/service watchdog, not a simulated motion duration.
    # Sim time can be paused, delayed, or jump backwards while Gazebo loads;
    # use the same monotonic wall-clock semantics as the service wait above.
    end = time.monotonic() + timeout_s
    while "xml" not in got:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() > end:
            raise JointsUnresolved(
                "resolved %d joints from %s but %s never arrived within "
                "%.0f s, so their limits are unknown. Refusing to run "
                "unbounded: the rate and limit clamps are the only thing "
                "between a servo transient and a joint stop."
                % (len(names), controller, description_topic, timeout_s))

    limits = parse_urdf_limits(got["xml"], names)
    unbounded = [n for n, (lo, hi) in zip(names, limits)
                 if not np.isfinite(lo) or not np.isfinite(hi)]
    if unbounded:
        raise JointsUnresolved(
            "these joints are claimed by %s but carry no <limit> in the URDF: "
            "%s. A fabricated bound is a silent clamp; fix the description "
            "rather than defaulting here." % (controller, unbounded))
    return names, limits
