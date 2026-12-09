"""Initialize existing ros2_control controllers without overlapping RPC retries.

Only startup coordination lives here; controller implementations and command
interfaces remain ros2_control's. Service discovery and /clock existence alone
cannot prove that Gazebo's update loop is advancing. The server completes
switches in that update loop, while its service callback waits on a condition.
An unanswered mutating request is never replayed: a client timeout does not
cancel work at the server. Acknowledged failures can be retried after reading
actual lifecycle state. All waits use monotonic wall deadlines.
"""
from dataclasses import dataclass
import math
import time


class StartupFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    timeout_s: float
    max_attempts: int
    response_grace_s: float
    poll_period_s: float
    clock_advances: int

    def __post_init__(self):
        for key in ('timeout_s', 'response_grace_s', 'poll_period_s'):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(key + ' must be finite and positive')
        for key in ('max_attempts', 'clock_advances'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(key + ' must be a positive integer')
        if self.poll_period_s >= self.timeout_s:
            raise ValueError('poll_period_s must be below timeout_s')


class Initializer:
    """ROS-independent lifecycle driver with a single outstanding request."""

    def __init__(self, interface, config, now=time.monotonic):
        self.io, self.c, self.now = interface, config, now

    def _wait(self, ready, budget, reason):
        start = self.now()
        clock_start = self.io.clock_stamp
        deadline = start + budget
        while True:
            if not self.io.ok():
                raise StartupFailure('CANCELLED: ' + reason)
            if ready():
                return
            remaining = deadline - self.now()
            if remaining <= 0:
                raise StartupFailure(
                    '%s: elapsed=%.3f >= budget=%.3f s wall; clock_start_ns=%s clock_now_ns=%s'
                    % (reason, self.now() - start, budget, clock_start, self.io.clock_stamp))
            self.io.spin(min(self.c.poll_period_s, remaining))

    def _clock_ready(self):
        self.io.log('WAIT_CLOCK: require %d fresh advances within %.3f s wall'
                    % (self.c.clock_advances, self.c.timeout_s))
        previous, advances = self.io.clock_stamp, 0
        def progressed():
            nonlocal previous, advances
            current = self.io.clock_stamp
            if current is not None and previous is not None:
                if current > previous:
                    advances += 1
                elif current < previous:
                    advances = 0
            previous = current
            return advances >= self.c.clock_advances
        self._wait(progressed, self.c.timeout_s, 'CLOCK_NOT_ADVANCING')

    def _call(self, operation, name=''):
        label = operation + (' ' + name if name else '')
        self.io.log('REQUEST ' + label)
        self._wait(lambda: self.io.service_ready(operation), self.c.timeout_s,
                   'SERVICE_UNAVAILABLE ' + label)
        future = self.io.send(operation, name, self.c.timeout_s)
        # The client must allow the server's entire switch budget to elapse.
        budget = self.c.timeout_s + (self.c.response_grace_s if operation == 'switch' else 0.)
        try:
            self._wait(future.done, budget, 'RPC_TIMEOUT ' + label)
            response = future.result()
            if response is None:
                raise StartupFailure('EMPTY_RESPONSE ' + label)
            return response
        except Exception as exc:
            # Removing the local future does NOT cancel a server-side switch.
            # Abort startup; do not issue another mutation with unknown state.
            self.io.abandon(operation, future)
            if isinstance(exc, StartupFailure):
                raise
            raise StartupFailure('RPC_FAILED %s: %s' % (label, exc)) from exc

    def _states(self):
        return {c.name: c.state for c in self._call('list').controller}

    def run(self, names):
        if not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError('controllers must contain nonempty names')
        if len(set(names)) != len(names):
            raise ValueError('controllers must be unique')
        self._clock_ready()
        for name in names:
            for attempt in range(1, self.c.max_attempts + 1):
                state = self._states().get(name)
                self.io.log('%s: attempt=%d/%d state=%s'
                            % (name, attempt, self.c.max_attempts, state or 'not_loaded'))
                if state == 'active':
                    break
                if state is None:
                    if not self._call('load', name).ok:
                        continue
                    state = 'unconfigured'
                if state == 'unconfigured':
                    if not self._call('configure', name).ok:
                        continue
                    state = 'inactive'
                if state != 'inactive':
                    raise StartupFailure('%s: unsupported lifecycle state=%s' % (name, state))
                self._clock_ready()
                if not self._call('switch', name).ok:
                    continue
                if self._states().get(name) == 'active':
                    break
            else:
                raise StartupFailure('%s: ACKNOWLEDGED_FAILURE attempts=%d/%d'
                                     % (name, self.c.max_attempts, self.c.max_attempts))
            self.io.log(name + ': verified active')
        states = self._states()
        missing = [n for n in names if states.get(n) != 'active']
        if missing:
            raise StartupFailure('FINAL_VERIFY_FAILED: not active: ' + ', '.join(missing))
        self.io.log('CONTROLLERS_READY: ' + ', '.join(names))


class RosInterface:
    def __init__(self, node, manager):
        from controller_manager_msgs.srv import (
            ConfigureController, ListControllers, LoadController, SwitchController)
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        self.node = node
        self.clock_stamp = None
        self.types = dict(list=ListControllers, load=LoadController,
                          configure=ConfigureController, switch=SwitchController)
        paths = dict(list='list_controllers', load='load_controller',
                     configure='configure_controller', switch='switch_controller')
        self.clients = {key: node.create_client(kind, manager.rstrip('/') + '/' + paths[key])
                        for key, kind in self.types.items()}
        self.clock_sub = node.create_subscription(Clock, '/clock', self._on_clock,
                                                  qos_profile_sensor_data)

    def _on_clock(self, message):
        self.clock_stamp = message.clock.sec * 10**9 + message.clock.nanosec

    def ok(self):
        import rclpy
        from visual_servo_core import node_runtime as RT
        return rclpy.ok() and not RT.stopped()

    def spin(self, seconds):
        import rclpy
        rclpy.spin_once(self.node, timeout_sec=seconds)

    def log(self, message):
        self.node.get_logger().info(message)

    def service_ready(self, operation):
        return self.clients[operation].service_is_ready()

    def send(self, operation, name, timeout):
        request = self.types[operation].Request()
        if operation in ('load', 'configure'):
            request.name = name
        elif operation == 'switch':
            from rclpy.duration import Duration
            request.activate_controllers = [name]
            request.deactivate_controllers = []
            request.strictness = request.STRICT
            request.activate_asap = True
            request.timeout = Duration(seconds=timeout).to_msg()
        return self.clients[operation].call_async(request)

    def abandon(self, operation, future):
        self.clients[operation].remove_pending_request(future)
        future.cancel()


def configuration_defaults():
    from pathlib import Path
    import yaml
    from ament_index_python.packages import get_package_share_directory
    path = Path(get_package_share_directory('ua_ibvs_sim')) / 'config/controller_startup.yaml'
    return yaml.safe_load(path.read_text())['/**']['ros__parameters']


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from visual_servo_core import node_runtime as RT
    RT.init(args)
    node = Node('controller_startup')
    try:
        defaults = configuration_defaults()
        for key, value in defaults.items():
            node.declare_parameter(key, value)
        node.declare_parameter('controllers', ['joint_state_broadcaster', 'arm_velocity_controller'])
        node.declare_parameter('controller_manager', '/controller_manager')
        config = Config(**{key: node.get_parameter(key).value for key in defaults})
        manager = node.get_parameter('controller_manager').value
        if not manager.startswith('/') or not manager.strip('/'):
            raise ValueError('controller_manager must be an absolute non-root ROS name')
        Initializer(RosInterface(node, manager), config).run(node.get_parameter('controllers').value)
        return 0
    except Exception as exc:
        node.get_logger().error('CONTROLLER_STARTUP_FAILED: %s' % exc)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
