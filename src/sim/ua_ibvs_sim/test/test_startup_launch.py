"""Use the actual ROS launch engine; no Gazebo or robot process is started."""
import sys
import time

import pytest

pytest.importorskip('launch', reason='ROS Humble launch Python library unavailable')
from launch import LaunchDescription, LaunchService
from launch.actions import EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnShutdown

from ua_ibvs_sim.startup_launch import ControllersReady, after_controllers_ready, on_success


def capture(items, value):
    return OpaqueFunction(function=lambda context: items.append(value) or [])


def run(actions):
    service = LaunchService()
    service.include_launch_description(LaunchDescription(actions))
    return service.run()


def test_ready_gate_runs_once_even_if_event_is_repeated():
    calls = []
    gate = after_controllers_ready([capture(calls, 'home')])
    run([gate, EmitEvent(event=ControllersReady()), EmitEvent(event=ControllersReady())])
    assert calls == ['home']


def test_no_readiness_event_never_starts_control_clients():
    calls = []
    run([after_controllers_ready([capture(calls, 'servo')])])
    assert calls == []


def test_activation_after_wall_delay_has_no_second_delay():
    calls, clock = [], [0.]
    gate = after_controllers_ready([capture(calls, 'servo')], minimum_delay_s=45., now=lambda: clock[0])
    clock[0] = 100.
    run([gate, EmitEvent(event=ControllersReady())])
    assert calls == ['servo']


def test_early_activation_preserves_minimum_wall_delay():
    times = []
    start = time.monotonic()
    gate = after_controllers_ready(
        [OpaqueFunction(function=lambda context: times.append(time.monotonic()) or [])],
        minimum_delay_s=.05)
    run([gate, EmitEvent(event=ControllersReady())])
    assert len(times) == 1 and times[0] - start >= .05


@pytest.mark.parametrize('returncode', [0, 1])
def test_real_process_exit_releases_clients_only_on_success(returncode):
    calls, reasons = [], []
    process = ExecuteProcess(cmd=[sys.executable, '-c', 'raise SystemExit(%d)' % returncode],
                             output='log')
    shutdown = RegisterEventHandler(OnShutdown(
        on_shutdown=lambda event, context: reasons.append(event.reason) or []))
    exited = RegisterEventHandler(OnProcessExit(target_action=process,
        on_exit=on_success([EmitEvent(event=ControllersReady())], 'controller initialization')))
    gate = after_controllers_ready([capture(calls, 'home/servo/sequencer')])
    run([gate, exited, shutdown, process])
    if returncode:
        assert calls == []
        assert any('controller initialization failed (exit=1)' in r for r in reasons)
    else:
        assert calls == ['home/servo/sequencer']


def test_shutdown_does_not_trigger_new_startup_or_failure_actions():
    from launch import LaunchContext
    from types import SimpleNamespace as NS
    context = LaunchContext()
    context._set_is_shutdown(True)
    assert on_success([object()], 'controller initialization')(NS(returncode=0), context) == []
    assert on_success([object()], 'controller initialization')(NS(returncode=1), context) == []


@pytest.mark.parametrize('delay', [-1., float('nan'), float('inf')])
def test_invalid_launch_delays_rejected(delay):
    with pytest.raises(ValueError, match='pipeline_delay_s'):
        after_controllers_ready([], delay)
