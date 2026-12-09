"""Where a servo law's output goes, and in what units.

WHY THIS EXISTS, AND IT IS NOT A REFACTOR.

Both servo laws compute a joint DISPLACEMENT `dq` over the measured frame
interval, clamp it against the joint limits and the rate ceiling, and under
ROS 1 published the resulting absolute position `q_new`. That was correct
there: the simulation these laws were written against loaded

    position_controllers/JointGroupPositionController      (potato_arm_sim)

The benchmark they are now launched against does not:

    velocity_controllers/JointGroupVelocityController       (ua_ibvs_sim)

and its command topic is `/arm_velocity_controller/commands`, not
`/arm_controller/command`. Publishing the ROS 1 payload there is not a units
mismatch that shows up as sluggishness -- it hands a POSITION like -1.57 or
2.73 to a controller that reads it as **radians per second**, i.e. an order of
magnitude past the arm's 0.4 rad/s ceiling, into the joint limits, on the first
frame the law acts.

Nothing about the topic name or the message type reveals the difference:
`Float64MultiArray` either way. So this module makes the interface EXPLICIT,
converts correctly for both, and VERIFIES the choice against the controller
that is actually running rather than trusting the launch file.

    command_interface: "position"   publish q_new                (ROS 1 default)
    command_interface: "velocity"   publish (q_new - q) / dt

The velocity form is derived from the SAME clamped q_new, so both carry the
identical joint-limit refusal and rate ceiling; they are two encodings of one
decision, not two control laws.

See docs/migration/ROS2_PORT.md M-23.
"""
import numpy as np
from std_msgs.msg import Float64MultiArray

try:
    from controller_manager_msgs.srv import ListControllers
except ImportError:                                      # pragma: no cover
    ListControllers = None

POSITION = "position"
VELOCITY = "velocity"


def rate_caps(n, cap=None):
    """Per-joint rate ceiling (rad/s) for the first n joints of this arm.

    min(cap, URDF <limit velocity>) per joint (readiness T2.1). cap defaults to
    the servo's max_joint_rate default (params.SPEC, 0.8 rad/s), so every path
    -- servo, sequencer legs, search sweep, home_pose, residual -- is held to the
    servo's ceiling and never to more than the URDF allows. Joints beyond the
    known order get the tightest known cap.
    """
    from visual_servo_core import urdf_limits, vs_common as V
    if cap is None:
        from visual_servo_control.params import SPEC
        cap = float(SPEC["max_joint_rate"][1])
    lim = urdf_limits.joint_limits()
    known = [min(cap, float(lim[j]["velocity"])) for j in V.JOINT_ORDER]
    return np.array([known[i] if i < len(known) else min(known) for i in range(n)])


# Substrings that identify a controller's interface from its ros2_control type.
_POSITION_TYPES = ("position_controllers/",)
_VELOCITY_TYPES = ("velocity_controllers/",)


class CommandPublisher:
    """Publishes a servo law's output on the configured interface."""

    def __init__(self, node, topic, interface, extra_zeros=0):
        if interface not in (POSITION, VELOCITY):
            raise ValueError(
                "command_interface must be %r or %r, not %r"
                % (POSITION, VELOCITY, interface))
        self.node = node
        self.interface = interface
        self.topic = topic
        # Pad the payload out to a controller that claims MORE joints than the
        # law drives. It is NOT the mechanism for a law that drives a prefix of
        # this arm's joints -- see `publish`, which holds those instead.
        self.extra_zeros = int(extra_zeros)
        self.pub = node.create_publisher(Float64MultiArray, topic, 1)
        # THE RATE CEILING ON EVERY COMMAND (readiness T2.1). The velocity form
        # is (q_new - q)/dt against the MEASURED q, so a stalled arm under an
        # integrating reference produced unbounded commands: 3.46 rad/s in the
        # report's search sweep, 13.8 rad/s in a place leg (2026-10-29), against
        # a 1.5 rad/s URDF limit. joint_rate_clamp:=false restores that.
        if not node.has_parameter("joint_rate_clamp"):
            node.declare_parameter("joint_rate_clamp", True)
        self.clamp = bool(node.get_parameter("joint_rate_clamp").value)
        # KEEP OFF THE POSITION LIMITS. DART 6.12 (Gazebo Fortress) loses a
        # velocity-commanded joint once it reaches its position limit
        # (gz-sim #1684; fixed upstream in dartsim/dart#1774, not backported to
        # Fortress). MEASURED (T3/S38_place_seed2): shoulder_y reached its URDF
        # upper limit 2.932 in the place back-out and never left it, commanded
        # -0.800 rad/s for 6 s while every other joint followed its command; S37
        # the same until the 5 N m effort limit freed it. So no command may
        # carry a joint closer than joint_limit_margin_rad to its URDF limit:
        # the component that would is cut to stop at the margin. 0 = off.
        # source: CHOICE -- 0.02 rad, half of one 0.8 rad/s step at the
        # sequencer's 20 Hz plan rate.
        if not node.has_parameter("joint_limit_margin_rad"):
            node.declare_parameter("joint_limit_margin_rad", 0.02)
        self.margin = float(node.get_parameter("joint_limit_margin_rad").value)
        self._bounds = None
        self.limit_stops = 0
        self._caps = {}
        self.clamped = 0
        self.peak_requested = 0.0

    def publish(self, q, q_new, dt):
        """Send the command for one control step.

        q, q_new: the joint vector before and after the clamped step.
        dt:       the MEASURED interval the step was computed over.

        A SHORT q_new MEANS "THE REST ARE HELD", AND IT IS RECONCILED HERE,
        BEFORE THE UNITS CONVERSION. PBVS drives four joints and holds the
        roll: `arm_kin.jacob_jaw` is 3x4 because wrist_rot turns the jaw about
        its own axis without translating it, so `vs_common.safe_step` returns a
        4-vector while `q` from /joint_states is 5 long.

        That used to be handled by appending `extra_zeros` AFTER the
        conversion, which is only correct when the conversion is a
        pass-through. Under `command_interface:=velocity` -- the benchmark's
        interface, and the default since the port (ROS2_PORT.md M-23) -- the
        subtraction happens FIRST and

            ValueError: operands could not be broadcast together
                        with shapes (4,) (5,)

        killed pbvs_node on the first tick after it was enabled. MEASURED
        2026-08-22 on `method:=pbvs`: the node died with exit code 1 the
        instant the sequencer switched the law on, so PBVS had never once run
        against the velocity interface.

        Padding after the conversion was also silently WRONG in the other
        direction: under `position` a trailing 0.0 commands the roll TO zero
        rather than holding it, which only looked right because the home pose
        has wrist_rot = 0.0. Holding the caller's own `q` gives both interfaces
        the same meaning -- position sends the current value, velocity sends
        exactly 0.0 -- which is what "two encodings of one decision" in this
        module's header actually requires.
        """
        q = np.asarray(q, dtype=float)
        q_new = np.asarray(q_new, dtype=float)
        if q_new.size < q.size:
            q_new = np.concatenate([q_new, q[q_new.size:]])
        elif q_new.size > q.size:
            raise ValueError(
                "command is wider than the measured joint vector: q_new has "
                "%d entries, /joint_states gave %d. Refusing to publish a "
                "command whose extra entries address joints this node cannot "
                "see." % (q_new.size, q.size))

        dt = max(float(dt), 1e-6)
        v = (q_new - q) / dt
        if self.clamp:
            v = self._limit(v)
        if self.margin > 0.0:
            v = self._keep_off_limits(q, v, dt)
        out = q + v * dt if self.interface == POSITION else v
        data = [float(v) for v in out] + [0.0] * self.extra_zeros
        self.pub.publish(Float64MultiArray(data=data))

    def _keep_off_limits(self, q, v, dt):
        """Cut each joint's rate so one step ends no closer than the margin to
        its URDF limit (and never pushes further into it)."""
        if self._bounds is None:
            from visual_servo_core import vs_common as V
            self._bounds = np.asarray(V.URDF_LIMITS, float)
        v = np.array(v, float)
        for i in range(min(v.size, len(self._bounds))):
            lo, hi = self._bounds[i, 0] + self.margin, self._bounds[i, 1] - self.margin
            if v[i] > 0.0 and q[i] + v[i] * dt > hi:
                v_new = max(0.0, (hi - q[i]) / dt)
            elif v[i] < 0.0 and q[i] + v[i] * dt < lo:
                v_new = min(0.0, (lo - q[i]) / dt)
            else:
                continue
            self.limit_stops += 1
            self.node.get_logger().warn(
                "joint-limit margin: joint %d at %.4f rad asked %+.3f rad/s, sent %+.3f "
                "(URDF [%.4f, %.4f], margin %.3f rad; %d stops so far)"
                % (i, q[i], v[i], v_new, self._bounds[i, 0], self._bounds[i, 1], self.margin,
                   self.limit_stops), throttle_duration_sec=2.0)
            v[i] = v_new
        return v

    def _limit(self, v):
        """Scale the WHOLE vector so no joint exceeds its cap: the direction of
        motion -- a straight jaw line, a servo step -- is kept, only slowed."""
        caps = self._caps.get(v.size)
        if caps is None:
            caps = self._caps[v.size] = rate_caps(v.size)
        ratio = np.abs(v) / caps
        worst = int(np.argmax(ratio))
        self.peak_requested = max(self.peak_requested, float(np.max(np.abs(v))))
        # a hair over the cap is the servo's own 0.8 rad/s step, rounded: not
        # a clamp (the first Gazebo run logged "scaled by 1.000" every tick)
        if ratio[worst] <= 1.0 + 1e-6:
            return v
        self.clamped += 1
        self.node.get_logger().warn(
            "joint-rate clamp: joint %d asked %.3f rad/s > cap %.3f rad/s; whole "
            "command scaled by %.3f (%d clamped so far, peak asked %.3f rad/s)"
            % (worst, abs(v[worst]), caps[worst], 1.0 / ratio[worst],
               self.clamped, self.peak_requested), throttle_duration_sec=2.0)
        return v / ratio[worst]

    # ------------------------------------------------------------- checking
    def verify_against_controller_manager(self, timeout_s=5.0):
        """Refuse a mismatch between our units and the live controller.

        Returns (ok, detail). `ok` is False ONLY on a positive contradiction --
        a controller_manager that cannot be reached is reported and tolerated,
        because these laws also run against hardware where there is none.

        Guessing here is not an option: the failure mode of getting it wrong is
        the arm being commanded at ten times its ceiling on the first frame.
        """
        if ListControllers is None:
            return True, "controller_manager_msgs not installed; not verified"

        import rclpy
        cli = self.node.create_client(
            ListControllers, "/controller_manager/list_controllers")
        if not cli.wait_for_service(timeout_sec=timeout_s):
            return True, ("no /controller_manager after %.0f s; not verified "
                          "(expected when driving hardware)" % timeout_s)
        fut = cli.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout_s)
        res = fut.result()
        if res is None:
            return True, "controller_manager did not answer; not verified"

        active = [c for c in res.controller if c.state == "active"]
        if not active:
            return True, "no active controller; not verified"

        wanted = _POSITION_TYPES if self.interface == POSITION else _VELOCITY_TYPES
        other = _VELOCITY_TYPES if self.interface == POSITION else _POSITION_TYPES

        matching = [c for c in active
                    if any(t in c.type for t in wanted)]
        conflicting = [c for c in active
                       if any(t in c.type for t in other)]

        if matching:
            return True, ("%s matches command_interface=%s"
                          % (matching[0].name, self.interface))
        if conflicting:
            c = conflicting[0]
            return False, (
                "command_interface=%s but the ACTIVE controller %s is %s. "
                "Publishing %s values to it would be read as %s: a joint "
                "position like -1.57 becomes -1.57 rad/s, past this arm's "
                "0.4 rad/s ceiling, on the first frame. Set "
                "command_interface:=%s, or load a controller that matches."
                % (self.interface, c.name, c.type, self.interface,
                   "rad/s" if self.interface == POSITION else "rad",
                   VELOCITY if self.interface == POSITION else POSITION))
        return True, ("active controllers %s are neither position nor velocity "
                      "group controllers; not verified"
                      % [c.name for c in active])
