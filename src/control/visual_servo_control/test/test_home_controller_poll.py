"""Controller replies may arrive after many home timer ticks."""
import ast
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS


def home():
    path = Path(__file__).resolve().parents[1] / 'visual_servo_control/home_pose_node.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'HomePose')
    methods = [m for m in cls.body if isinstance(m, ast.FunctionDef)
               and m.name in ('_controllers_ready', '_poll_states')]
    cls = ast.ClassDef(name='Home', bases=[], keywords=[], body=methods, decorator_list=[])
    ns = {'ListControllers': NS(Request=NS)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(path), 'exec'), ns)
    node = ns['Home']()
    node.want = ['joint_state_broadcaster', 'arm_velocity_controller']
    node.controllers_preverified = False        # D-83: the gate under test is the poll
    node._elapsed = lambda: 0.0                 # D-83: no 5 s re-ask in these tests
    node.calls = []
    def send(_):
        future = Future()
        node.calls.append(future)
        return future
    node._listc = NS(service_is_ready=lambda: True, call_async=send)
    node.get_logger = lambda: NS(warn=lambda *a, **kw: None)
    return node


def test_slow_controller_manager_has_only_one_request_outstanding():
    node = home()
    for _ in range(200):
        node._poll_states()
        assert not node._controllers_ready()
    assert len(node.calls) == 1


def test_late_active_reply_is_consumed_instead_of_overwritten():
    node = home()
    assert not node._controllers_ready()
    original = node.calls[0]
    for _ in range(20):
        node._poll_states()
        assert not node._controllers_ready()
    original.set_result(NS(controller=[NS(name=n, state='active') for n in node.want]))
    node._poll_states()
    assert node._controllers_ready()


def test_failed_future_does_not_crash_or_keep_stale_active_state():
    node = home()
    node._controllers_ready()
    node._last_states = set(node.want)
    node.calls[0].set_exception(RuntimeError('service disappeared'))
    node._poll_states()
    assert not node._controllers_ready()
    assert len(node.calls) == 2
