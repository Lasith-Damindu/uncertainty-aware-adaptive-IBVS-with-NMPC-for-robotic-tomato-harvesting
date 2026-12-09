"""Delayed services, paused clocks and lifecycle retries without ROS processes."""
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from ua_ibvs_sim.controller_startup import Config, Initializer, StartupFailure


CONFIG = Config(timeout_s=120., max_attempts=3, response_grace_s=5.,
                poll_period_s=.1, clock_advances=2)
NAMES = ['joint_state_broadcaster', 'arm_velocity_controller', 'gripper_controller']


class Simulator:
    def __init__(self, *, clock_after=0., switch_delay=.1, lost_ack=False):
        self.t = 0.
        self.clock_stamp = None
        self.clock_after, self.switch_delay, self.lost_ack = clock_after, switch_delay, lost_ack
        self.states, self.pending, self.calls, self.logs = {}, [], [], []
        self.max_pending = 0
        self.fail_switches = 0
        self.discovery_after = 0.
        self.stopped = False
        self.pause_after_configure = False
        self.rejected_but_active = False
        self.ok_without_activation = False

    def ok(self):
        return not self.stopped

    def log(self, message):
        self.logs.append(message)

    def service_ready(self, _):
        return self.t >= self.discovery_after

    def spin(self, duration):
        self.t += duration
        if self.t >= self.clock_after:
            self.clock_stamp = int(self.t * 1e7)
        for at, future, operation, name in list(self.pending):
            if at > self.t or future.done():
                continue
            self.pending.remove((at, future, operation, name))
            if operation == 'list':
                result = NS(controller=[NS(name=n, state=s) for n, s in self.states.items()])
            else:
                result = NS(ok=True)
                if operation == 'load':
                    self.states[name] = 'unconfigured'
                elif operation == 'configure':
                    self.states[name] = 'inactive'
                    if self.pause_after_configure:
                        self.clock_after = float('inf')
                elif self.fail_switches:
                    self.fail_switches -= 1
                    result.ok = False
                    if self.rejected_but_active:
                        self.states[name] = 'active'
                elif not self.ok_without_activation:
                    self.states[name] = 'active'
            if self.lost_ack and operation == 'switch':
                continue  # The server changed state, but no reply reaches the client.
            future.set_result(result)

    def send(self, operation, name, timeout):
        future = Future()
        self.calls.append((self.t, operation, name, timeout, future))
        delay = self.switch_delay if operation == 'switch' else .1
        self.pending.append((self.t + delay, future, operation, name))
        self.max_pending = max(self.max_pending, sum(not f.done() for *_, f in self.calls))
        return future

    def abandon(self, operation, future):
        future.cancel()

    def run(self, names=NAMES, config=CONFIG):
        return Initializer(self, config, now=lambda: self.t).run(names)


def test_slow_switch_keeps_same_future_and_verifies_all_controllers():
    sim = Simulator(switch_delay=35.)  # Beyond the former 3 x 10 s client wait.
    sim.run()
    assert set(sim.states.values()) == {'active'}
    assert [op for _, op, _, _, _ in sim.calls].count('switch') == len(NAMES)
    assert sim.max_pending == 1


def test_response_budget_covers_entire_server_switch_timeout():
    sim = Simulator(switch_delay=CONFIG.timeout_s + 1.)
    sim.run(names=NAMES[:1])
    assert sim.states[NAMES[0]] == 'active'
    assert len([c for c in sim.calls if c[1] == 'switch']) == 1


def test_slow_discovery_and_clock_do_not_start_switch_deadline():
    sim = Simulator(clock_after=50.)
    sim.discovery_after = 90.
    sim.run(names=NAMES[:1])
    assert sim.calls[0][0] >= 90.
    assert sim.max_pending == 1


@pytest.mark.parametrize('stamp', [None, 0, 1000])
def test_absent_or_paused_clock_stops_before_any_rpc(stamp):
    sim = Simulator(clock_after=float('inf'))
    sim.clock_stamp = stamp
    with pytest.raises(StartupFailure, match='CLOCK_NOT_ADVANCING'):
        sim.run()
    assert not sim.calls
    assert sim.t == pytest.approx(CONFIG.timeout_s)


def test_clock_stops_after_configuration_no_switch_is_sent():
    sim = Simulator()
    sim.pause_after_configure = True
    with pytest.raises(StartupFailure, match='CLOCK_NOT_ADVANCING'):
        sim.run()
    assert not any(c[1] == 'switch' for c in sim.calls)


def test_missing_service_is_bounded_without_sending_any_requests():
    sim = Simulator()
    sim.discovery_after = float('inf')
    with pytest.raises(StartupFailure, match='SERVICE_UNAVAILABLE list'):
        sim.run()
    assert not sim.calls


@pytest.mark.parametrize('lost_ack', [True, False])
def test_unanswered_switch_is_never_replayed_or_followed_by_another_controller(lost_ack):
    sim = Simulator(lost_ack=lost_ack,
                    switch_delay=.1 if lost_ack else float('inf'))
    with pytest.raises(StartupFailure, match='RPC_TIMEOUT switch'):
        sim.run()
    switches = [c for c in sim.calls if c[1] == 'switch']
    assert len(switches) == 1 and switches[0][2] == NAMES[0]
    assert sim.calls[-1] == switches[0]
    assert switches[0][-1].cancelled()
    assert sim.t - switches[0][0] == pytest.approx(CONFIG.timeout_s + CONFIG.response_grace_s)
    assert sim.max_pending == 1


def test_acknowledged_failure_retries_after_rechecking_state_without_reconfiguring():
    sim = Simulator()
    sim.fail_switches = 1
    sim.run(names=NAMES[:1])
    operations = [c[1] for c in sim.calls]
    assert operations.count('load') == operations.count('configure') == 1
    assert operations.count('switch') == 2
    assert operations[operations.index('switch') + 1] == 'list'


def test_controller_that_became_active_is_not_reconfigured_or_switched_again():
    sim = Simulator()
    sim.fail_switches, sim.rejected_but_active = 1, True
    sim.run(names=NAMES[:1])
    assert len([c for c in sim.calls if c[1] == 'switch']) == 1


def test_already_active_controllers_are_verified_without_mutations():
    sim = Simulator()
    sim.states = dict.fromkeys(NAMES, 'active')
    sim.run()
    assert all(c[1] == 'list' for c in sim.calls)


def test_repeated_rejection_is_bounded():
    sim = Simulator()
    sim.fail_switches = CONFIG.max_attempts + 1
    with pytest.raises(StartupFailure, match='ACKNOWLEDGED_FAILURE'):
        sim.run()
    assert len([c for c in sim.calls if c[1] == 'switch']) == CONFIG.max_attempts


def test_switch_ack_alone_is_not_controller_readiness():
    sim = Simulator()
    sim.ok_without_activation = True
    with pytest.raises(StartupFailure, match='ACKNOWLEDGED_FAILURE'):
        sim.run()
    assert not any('CONTROLLERS_READY' in s for s in sim.logs)


def test_cancellation_never_sends_a_command():
    sim = Simulator()
    sim.stopped = True
    with pytest.raises(StartupFailure, match='CANCELLED'):
        sim.run()
    assert not sim.calls


@pytest.mark.parametrize('change', [dict(timeout_s=0.), dict(response_grace_s=float('nan')),
    dict(poll_period_s=CONFIG.timeout_s), dict(max_attempts=0), dict(clock_advances=1.5)])
def test_invalid_budgets_rejected(change):
    with pytest.raises(ValueError):
        replace(CONFIG, **change)
