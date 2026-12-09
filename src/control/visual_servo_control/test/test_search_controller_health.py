"""A lost read-only controller reply must not strand harvest startup."""
import ast
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS


def runtime():
    path = Path(__file__).resolve().parents[1] / 'visual_servo_control/active_search_runtime.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ActiveSearchRuntime')
    methods = [m for m in cls.body if isinstance(m, ast.FunctionDef)
               and m.name == '_poll_search_health']
    cls = ast.ClassDef(name='Health', bases=[], keywords=[], body=methods, decorator_list=[])
    from visual_servo_core import joint_spec
    ns = {'ListControllers': NS(Request=NS), 'joint_spec': joint_spec}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(path), 'exec'), ns)
    node = ns['Health']()
    node.t = 0.
    node._now = lambda: node.t
    node._health_at = node._health_sent_at = -float('inf')
    node._health_future = None
    node._controller_ok = False
    node.search_config = NS(search_controller_max_age_s=2.)
    node.cmd = NS(topic='/arm_velocity_controller/commands', interface='velocity')
    node.calls, node.removed = [], []

    def send(_):
        future = Future()
        node.calls.append(future)
        return future

    node._health_cli = NS(service_is_ready=lambda: True, call_async=send,
                          remove_pending_request=node.removed.append)
    node.get_logger = lambda: NS(warn=lambda *a, **kw: None,
                                error=lambda *a, **kw: None)
    return node


def active_response():
    return NS(controller=[NS(name='arm_velocity_controller', state='active',
                             type='velocity_controllers/JointGroupVelocityController')])


def test_dropped_reply_expires_and_next_reply_restores_readiness():
    node = runtime()
    node._poll_search_health()
    lost = node.calls[0]
    for t in (.5, 1., 1.5):
        node.t = t
        node._poll_search_health()
    assert len(node.calls) == 1
    node.t = 2.
    node._poll_search_health()
    assert lost.cancelled() and node.removed == [lost]
    assert len(node.calls) == 2 and not node._controller_ok
    node.calls[1].set_result(active_response())
    node.t = 2.5
    node._poll_search_health()
    assert node._controller_ok and node._health_at == 2.5


def test_completed_reply_is_consumed_before_considering_retry():
    node = runtime()
    node._poll_search_health()
    node.calls[0].set_result(active_response())
    node.t = 2.
    node._poll_search_health()
    assert node._controller_ok
    assert not node.removed

def test_health_names_the_controller_not_the_command_topic():
    """Behind arm_cmd_arbiter the command topic is /arm_cmd/sequencer; the
    health check used to guess the controller name 'arm_cmd' from it and the
    startup gate never opened (readiness T1.4 regression, 2026-10-29)."""
    node = runtime()
    node.cmd = NS(topic='/arm_cmd/sequencer', interface='velocity')
    node._poll_search_health()
    node.calls[0].set_result(active_response())
    node.t = 0.5
    node._poll_search_health()
    assert node._controller_ok
