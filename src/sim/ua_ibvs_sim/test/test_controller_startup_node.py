"""Run the real startup entry point with only ROS/ament interfaces doubled."""
from concurrent.futures import Future
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from ua_ibvs_sim import controller_startup


@pytest.fixture
def ros(monkeypatch):
    env = NS(nodes=[], running=True, overrides={}, calls=[], states={})
    def module(name, **attrs):
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod
    def response(service, request):
        env.calls.append((service, request))
        future = Future()
        if service.endswith('/list_controllers'):
            result = NS(controller=[NS(name=n, state=s) for n, s in env.states.items()])
        else:
            result = NS(ok=True)
            if service.endswith('/load_controller'):
                env.states[request.name] = 'unconfigured'
            elif service.endswith('/configure_controller'):
                env.states[request.name] = 'inactive'
            else:
                for n in request.activate_controllers:
                    env.states[n] = 'active'
        future.set_result(result)
        return future
    class Node:
        def __init__(self, name):
            env.nodes.append(self)
            self.params, self.errors, self.logs = {}, [], []
            self.destroyed, self.stamp, self.callback = False, 0, None
        def declare_parameter(self, key, value):
            self.params[key] = env.overrides.get(key, value)
        def get_parameter(self, key):
            return NS(value=self.params[key])
        def create_client(self, kind, service):
            return NS(service_is_ready=lambda: True,
                      call_async=lambda req: response(service, req),
                      remove_pending_request=lambda f: None)
        def create_subscription(self, kind, topic, callback, qos):
            assert topic == '/clock'
            self.callback = callback
            return NS()
        def get_logger(self):
            return NS(info=self.logs.append, error=self.errors.append)
        def destroy_node(self):
            self.destroyed = True
    def spin(node, timeout_sec):
        node.stamp += 2_000_000
        node.callback(NS(clock=NS(sec=0, nanosec=node.stamp)))
    class Duration:
        def __init__(self, *, seconds):
            self.ns = round(seconds * 10**9)
        def to_msg(self):
            return NS(sec=self.ns // 10**9, nanosec=self.ns % 10**9)
    class Request:
        STRICT = 2
    module('rclpy', ok=lambda: env.running, spin_once=spin,
           shutdown=lambda: setattr(env, 'running', False))
    module('rclpy.node', Node=Node)
    module('rclpy.duration', Duration=Duration)
    module('rclpy.qos', qos_profile_sensor_data=NS())
    module('controller_manager_msgs')
    module('controller_manager_msgs.srv', **{
        n: NS(Request=Request) for n in ('ConfigureController', 'ListControllers',
                                        'LoadController', 'SwitchController')})
    module('rosgraph_msgs')
    module('rosgraph_msgs.msg', Clock=NS)
    module('ament_index_python')
    module('ament_index_python.packages', get_package_share_directory=lambda _: str(
        Path(__file__).resolve().parents[1]))
    runtime = NS(init=lambda args: None, stopped=lambda: False)
    module('visual_servo_core', node_runtime=runtime)
    monkeypatch.setitem(sys.modules, 'visual_servo_core.node_runtime', runtime)
    return env


def test_real_main_initializes_ros_interfaces_and_exits_success_only_after_verification(ros):
    ros.overrides['controllers'] = ['joint_state_broadcaster', 'arm_velocity_controller', 'gripper_controller']
    assert controller_startup.main() == 0
    node = ros.nodes[0]
    assert not node.errors and node.destroyed and not ros.running
    assert ros.states == dict.fromkeys(ros.overrides['controllers'], 'active')
    switches = [(s, r) for s, r in ros.calls if s.endswith('/switch_controller')]
    assert len(switches) == len(ros.states)
    for service, request in switches:
        assert service == '/controller_manager/switch_controller'
        assert request.strictness == request.STRICT and request.activate_asap
        assert request.deactivate_controllers == []
        assert request.timeout.sec + request.timeout.nanosec * 1e-9 == node.params['timeout_s']
    assert ros.calls[-1][0].endswith('/list_controllers')


@pytest.mark.parametrize('overrides, reason', [
    ({'timeout_s': 0.}, 'timeout_s'),
    ({'controller_manager': 'relative_name'}, 'absolute non-root'),
    ({'controllers': ['duplicate', 'duplicate']}, 'unique'),
])
def test_real_main_rejects_bad_parameters_and_exits_failure(ros, overrides, reason):
    ros.overrides.update(overrides)
    assert controller_startup.main() == 1
    assert reason in ros.nodes[0].errors[-1]
    assert not ros.calls and ros.nodes[0].destroyed and not ros.running
