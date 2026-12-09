"""Live gain tuning for the visual-servo laws, with safe application.

    from visual_servo_control.servo_tuner import ServoTuner
    self.tuner = ServoTuner(self, names, defaults={"lambda": 3.0, ...})
    ...
    self.tuner.apply_if_safe(idle=not self.enabled)   # once per control tick

WHY GAIN CHANGES ARE BUFFERED
-----------------------------
The servo command is dq = -lambda_eff * pinv(Js) @ e * dt. Moving `lambda`
from 3.0 to 6.0 between two frames doubles the commanded joint velocity in one
step, with the arm 65 mm from a fruit. That is a discontinuity in the actuator
command, not in a plot, and on the real arm it is a lurch.

So anything in params.BUFFERED is held until a moment when applying it cannot
produce a step:

    * the servo is disabled or idle          -> apply immediately
    * the servo is actively converging       -> hold, and say so

Everything else -- tolerances, tracking parameters, the believed fruit radius
-- changes the DECISION rather than the command magnitude, so it lands at once.

Both the buffering and the landing are logged, because a slider that appears
to do nothing for ten seconds is otherwise indistinguishable from a broken one.

ROS 2 PORT NOTE (docs/migration/ROS2_PORT.md M-22)
--------------------------------------------------
dynamic_reconfigure is gone; this watches the node's own parameters through
`add_on_set_parameters_callback`.

There is one honest wrinkle, and it is the reason this file explains itself at
length. A buffered set is ACCEPTED at the parameter layer and then NOT applied
until the servo is idle, so for that interval `ros2 param get` reports a value
the control law is not yet using. That is exactly the disagreement the detector
port refused to introduce (M-08) -- but here it is the DELIBERATE, documented
behaviour of the original, it is temporary, it is announced in the log at both
ends, and the alternative (refusing the set) would mean a tuning session could
not queue a gain change at all while the arm was moving. The distinction worth
holding onto: the detector clamped SILENTLY to a value the user never asked
for; this defers, loudly, to the value the user did ask for.
"""
from rcl_interfaces.msg import SetParametersResult

from visual_servo_control import params as P


class ServoTuner:
    def __init__(self, node, names, defaults=None):
        """node: the servo node whose attributes we drive.

        names: the parameters this law actually uses.
        defaults: {name: value} overriding params.PARAMS, so each law keeps
        its own tuned gain instead of all of them taking one number.
        """
        self.node = node
        self.names = tuple(names)
        self._pending = {}
        self._current = P.declare(node, self.names, defaults)
        self._set(self._current, why="startup")
        node.add_on_set_parameters_callback(self._on_set)

    # ------------------------------------------------------------- callback
    def _on_set(self, params):
        """Runs BEFORE the values are applied. Never rejects a legal value.

        Range violations are already refused by rclpy from the descriptor, so
        anything arriving here is in range; the only decision left is WHEN to
        act on it.
        """
        immediate, held = {}, {}
        for p in params:
            if p.name not in self.names:
                continue
            if self._current.get(p.name) == p.value:
                continue
            (held if p.name in P.BUFFERED else immediate)[p.name] = p.value

        if immediate:
            self._set(immediate, why="live")
        if held:
            self._pending.update(held)
            self.node.get_logger().info(
                "servo: BUFFERED %s until the servo is idle (changing a gain "
                "mid-approach steps the commanded joint velocity). `ros2 param "
                "get` will report the new value before the law uses it."
                % ", ".join("%s=%s" % (k, v) for k, v in sorted(held.items())))
        for k, v in list(immediate.items()) + list(held.items()):
            self._current[k] = v
        return SetParametersResult(successful=True)

    # --------------------------------------------------------------- apply
    def _set(self, vals, why):
        applied = []
        for k, v in sorted(vals.items()):
            attr = P.ATTR.get(k)
            if attr is not None and hasattr(self.node, attr):
                setattr(self.node, attr, v)
                applied.append("%s=%s" % (attr, v))
            if k in P.TUNE_KEYS and hasattr(self.node, "tune"):
                # miss_tolerance is an int in the tracker's API.
                self.node.tune[k] = int(v) if k == "miss_tolerance" else v
                applied.append("tune[%s]=%s" % (k, v))
        if applied:
            self.node.get_logger().info(
                "servo: applied (%s) %s" % (why, " ".join(applied)))

    def apply_if_safe(self, idle):
        """Call once per control tick. Lands buffered gains when idle."""
        if not self._pending:
            return
        if not idle:
            self.node.get_logger().info(
                "servo: %d gain change(s) still buffered, waiting for the "
                "servo to go idle" % len(self._pending),
                throttle_duration_sec=5.0)
            return
        pend, self._pending = self._pending, {}
        self._set(pend, why="buffered -> idle")
