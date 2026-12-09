"""Exercise the complete node constructor, including its actual imports.

Run in a subprocess so ROS interface doubles cannot leak into other tests.
The package modules and YAML/SDF files are real; no StartupConfig binding is
injected. This catches startup NameErrors that extracted-method tests miss.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest


SIM_PACKAGE = Path(__file__).resolve().parents[1]


def run_constructor(package_dir, plugin_prefix, overrides):
    """Child-process entry point; replace only ROS/ament process interfaces."""
    from types import ModuleType, SimpleNamespace as NS

    def module(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        sys.modules[name] = result
        return result

    class Node:
        def __init__(self, name):
            self.name = name
            self.params, self.publishers, self.subscriptions, self.timers = {}, {}, [], []
            self.errors = []

        def declare_parameter(self, name, default):
            self.params[name] = overrides.get(name, default)

        def get_parameter(self, name):
            return NS(value=self.params[name])

        def create_publisher(self, message_type, topic, qos):
            messages = []
            pub = NS(messages=messages, publish=messages.append, qos=qos)
            self.publishers[topic] = pub
            return pub

        def create_subscription(self, message_type, topic, callback, qos):
            sub = NS(topic=topic, callback=callback)
            self.subscriptions.append(sub)
            return sub

        def create_timer(self, period, callback):
            timer = NS(period=period, callback=callback)
            self.timers.append(timer)
            return timer

        def get_clock(self):
            return NS(now=lambda: NS(nanoseconds=0))

        def get_logger(self):
            return NS(info=lambda *a: None, warn=lambda *a: None, error=self.errors.append)

    module('rclpy')
    module('rclpy.node', Node=Node)
    module('rclpy.qos', QoSProfile=NS,
           DurabilityPolicy=NS(TRANSIENT_LOCAL='transient_local'),
           HistoryPolicy=NS(KEEP_LAST='keep_last'))
    module('rclpy.executors', ExternalShutdownException=RuntimeError,
           SingleThreadedExecutor=NS)
    module('rclpy.signals', SignalHandlerOptions=NS(NO=0))
    module('std_msgs')
    module('std_msgs.msg', String=NS, Bool=NS)
    module('tf2_msgs')
    module('tf2_msgs.msg', TFMessage=NS)
    module('ament_index_python')
    shares = {
        'ua_ibvs_sim': package_dir,
        'tomato_plantation_description': package_dir.parent / 'tomato_plantation_description',
    }
    module('ament_index_python.packages',
           get_package_share_directory=lambda name: str(shares[name]),
           get_package_prefix=lambda name: str({'harvest_gazebo_plugins': plugin_prefix}[name]))
    sys.path.insert(0, str(package_dir))
    sys.path.insert(0, str(package_dir.parents[1] / 'common/visual_servo_core'))

    # Import the real module exactly as the console entry point does. In
    # particular, do not patch the missing symbol into the node's globals.
    from ua_ibvs_sim.fruit_field import FruitField
    from ua_ibvs_sim.grip_startup import StartupConfig

    node = FruitField()
    assert isinstance(node.grip_startup, StartupConfig)
    assert not node.errors, node.errors
    assert node.anchors and node.template and node.embed_frac is not None
    assert node.spawned == {} and node.startup_records == {} and not node._done
    assert [m.data for m in node.pub_ready.messages] == [False]
    assert node.pub_ready.qos.durability == 'transient_local'
    assert len(node.subscriptions) == 2  # Real LinkPoseCache subscribes to both streams.
    assert len(node.timers) == 1 and node._timer.callback == node._tick
    print(json.dumps(dict(config=vars(node.grip_startup), num_fruit=node.params['num_fruit'])))


@pytest.fixture
def constructor(tmp_path):
    # Constructor checks the installed path. This marker is deliberately not
    # a compiled plugin and is never loaded; native validation is a separate test.
    lib = tmp_path / 'lib/libharvest_gripper_joint.so'
    lib.parent.mkdir()
    lib.touch()

    def run(overrides=None):
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(SIM_PACKAGE),
             str(tmp_path), json.dumps(overrides or {})],
            capture_output=True, text=True, timeout=30)
    return run


def test_complete_constructor_loads_startup_config_and_stays_unready(constructor):
    import yaml
    defaults = yaml.safe_load((SIM_PACKAGE / 'config/fruit_startup.yaml').read_text())['/**']['ros__parameters']
    result = constructor()
    assert result.returncode == 0, result.stderr
    cfg = json.loads(result.stdout)['config']
    assert cfg == dict(ready_timeout=defaults['grip_plugin_ready_timeout_s'],
                      ack_timeout=defaults['grip_detach_ack_timeout_s'],
                      retry_period=defaults['grip_detach_retry_period_s'],
                      max_requests=defaults['grip_detach_max_retries'])


def test_constructor_applies_distinct_readiness_and_ack_parameters(constructor):
    result = constructor(dict(num_fruit=112, grip_plugin_ready_timeout_s=12.,
                              grip_detach_ack_timeout_s=7.,
                              grip_detach_retry_period_s=.5, grip_detach_max_retries=4))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == dict(num_fruit=112, config=dict(
        ready_timeout=12., ack_timeout=7., retry_period=.5, max_requests=4))


def test_constructor_rejects_invalid_ack_budget_before_starting(constructor):
    result = constructor(dict(grip_detach_ack_timeout_s=0.))
    assert result.returncode != 0
    assert 'ValueError: ack_timeout must be finite and positive' in result.stderr


if __name__ == '__main__':
    run_constructor(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]))
