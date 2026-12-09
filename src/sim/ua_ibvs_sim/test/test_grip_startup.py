from types import SimpleNamespace as NS

import pytest

from ua_ibvs_sim.grip_startup import Handshake, StartupConfig, latest_state
from ua_ibvs_sim import gz_services as gz


def config(**changes):
    values = dict(ready_timeout=15., ack_timeout=15., retry_period=1., max_requests=8)
    values.update(changes)
    return StartupConfig(**values)


def test_late_plugin_does_not_consume_detach_budget_or_retries():
    h = Handshake(config(), 0.)
    for t in range(14):
        assert not h.step(float(t))
        assert not h.done and h.requests == 0
    assert h.step(14., "attached")
    assert h.phase == "WAIT_DETACH_ACK" and h.ready_at == 14.
    h.step(16., "detached")  # Beyond the OLD combined 15 second deadline.
    assert h.phase == "ACTIVE" and h.metrics(16.)["ack_wall_s"] == 2.


def test_plugin_never_ready_is_separate_failure_with_no_detaches():
    h = Handshake(config(), 0.)
    h.step(15.)
    assert h.phase == "PLUGIN_READY_TIMEOUT" and h.requests == 0


def test_ack_timeout_retries_bounded_and_spaced_after_readiness():
    h = Handshake(config(), 0.)
    sent = []
    for n in range(300):
        t = n / 10
        if h.step(t, "attached" if t >= 10 else None):
            sent.append(t)
    assert h.phase == "DETACH_ACK_TIMEOUT"
    assert sent == list(range(10, 18))
    assert h.finished_at == 25.


def test_received_detached_current_state_needs_no_additional_request():
    h = Handshake(config(), 0.)
    assert not h.step(2., "detached")
    assert h.phase == "ACTIVE" and h.requests == 0


def test_state_parser_uses_latest_complete_protocol_value():
    assert latest_state('data: "detached"\ndata: "attached"\n') == "attached"
    assert latest_state('data: "attached"\ndata: "detached') == "attached"
    assert latest_state('error: detached publisher unavailable') is None
    assert latest_state('data: "detached"') == "detached"


def test_rejection_is_distinct_from_absent_ack():
    h = Handshake(config(), 0.)
    h.step(1., "rejected")
    assert h.phase == "DETACH_REJECTED_FAILED"


@pytest.mark.parametrize("changes", [dict(ready_timeout=-1), dict(ack_timeout=float("nan")),
    dict(retry_period=15.), dict(max_requests=0), dict(max_requests=2.5)])
def test_reject_unsafe_settings(changes):
    with pytest.raises(ValueError):
        config(**changes)


@pytest.mark.parametrize("count", [112])
def test_dense_serial_initialization_with_late_discovery_and_lost_first_ack(count):
    active = 0
    for index in range(count):
        h = Handshake(config(), 0.)
        ready = (index % 15) + .1
        assert h.step(ready, "attached")
        # First detached event lost. Replayed CURRENT state recovers, without
        # re-attaching the body or consuming another startup timeout.
        assert not h.step(ready + .2, "detached")
        active += h.phase == "ACTIVE"
    assert active == 112


class Clock:
    now = 0.
    def time(self):
        return self.now
    def sleep(self, dt):
        self.now += dt


def run_transport(monkeypatch, ready=14., ack=True):
    clock, requests, metrics = Clock(), [], {}
    class Proc:
        def __init__(self, *args, **kwargs):
            requests.append(clock.now)
        def poll(self):
            return 0
        def wait(self, **kwargs):
            return 0
    class Watch:
        proc = NS(poll=lambda: None)
        def drain(self):
            if ack and requests and clock.now >= requests[0] + 2.:
                return 'data: "attached"\ndata: "detached"'
            return 'data: "attached"' if clock.now >= ready else ''
    monkeypatch.setattr(gz, "GZ_BIN", "ign")
    monkeypatch.setattr(gz.time, "monotonic", clock.time)
    monkeypatch.setattr(gz.time, "sleep", clock.sleep)
    monkeypatch.setattr(gz.subprocess, "Popen", Proc)
    ok, _ = gz.sever_and_confirm('/detach', '/state', watch=Watch(), metrics=metrics)
    return ok, requests, metrics


def test_real_transport_loop_waits_for_ready_before_starting_ack_clock(monkeypatch):
    ok, requests, metrics = run_transport(monkeypatch)
    assert ok and min(requests) >= 14.
    assert metrics["outcome"] == "ACTIVE"
    assert metrics["total_wall_s"] > 15.


@pytest.mark.parametrize("ready,ack,outcome", [
    (float("inf"), True, "PLUGIN_READY_TIMEOUT"), (1., False, "DETACH_ACK_TIMEOUT")])
def test_real_transport_loop_classifies_failure(monkeypatch, ready, ack, outcome):
    ok, requests, metrics = run_transport(monkeypatch, ready, ack)
    assert not ok and metrics["outcome"] == outcome
    assert len(requests) <= 8


@pytest.mark.parametrize('reply,expected', [('', None), ('name: "other_world"', None),
    ('name: "world" model { name: "fruit" }', True),
    ('name: "world" model { name: "plant" }', False)])
def test_scene_query_requires_complete_reply_not_silence(monkeypatch, reply, expected):
    monkeypatch.setattr(gz, 'call', lambda *a: (True, reply))
    assert gz.model_present('world', 'fruit') is expected


def test_remove_ack_does_not_count_as_completed_removal(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(gz.time, 'monotonic', clock.time)
    monkeypatch.setattr(gz.time, 'sleep', clock.sleep)
    monkeypatch.setattr(gz, 'remove', lambda *a, **kw: (True, 'queued'))
    monkeypatch.setattr(gz, 'model_present', lambda *a, **kw: None)
    ok, detail = gz.remove_confirmed('world', 'fruit', 1.)
    assert not ok and 'REMOVE_CONFIRM_TIMEOUT' in detail


def test_transport_tools_are_derived_from_the_cli_description(tmp_path):
    """The direct service tool path comes from the transport YAML and the
    Ruby COMMANDS table, as the `ign` wrapper derives it (never transcribed)."""
    tools = tmp_path / "libexec" / "gz" / "transport11"
    tools.mkdir(parents=True)
    for t in ("ign-transport-service", "ign-transport-topic"):
        (tools / t).write_text("#!/bin/sh\n")
        (tools / t).chmod(0o755)
    rb = tmp_path / "lib" / "ruby" / "gz"
    rb.mkdir(parents=True)
    (rb / "cmdtransport11.rb").write_text(
        'COMMANDS = {\n  "service" => "../../../libexec/gz/transport11/ign-transport-service",\n'
        '  "topic" => "../../../libexec/gz/transport11/ign-transport-topic",\n}\n')
    share = tmp_path / "share"
    share.mkdir()
    (share / "transport11.yaml").write_text(
        "library_path: %s\n" % (rb / "cmdtransport11"))
    got = gz._derive_transport_tools((str(share),))
    assert got == {"service": str(tools / "ign-transport-service"),
                   "topic": str(tools / "ign-transport-topic")}
    assert gz._derive_transport_tools((str(tmp_path / "nowhere"),)) == {}


def test_run_uses_the_direct_tool_without_the_subcommand(monkeypatch):
    seen = {}

    class P:
        returncode = 0

        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd

        def communicate(self, timeout=None):
            return "data: true", ""
    monkeypatch.setattr(gz, "TRANSPORT_TOOLS", {"service": "/x/ign-transport-service"})
    monkeypatch.setattr(gz.subprocess, "Popen", P)
    assert gz._run(["service", "-s", "/a"], 1.0)[0]
    assert seen["cmd"] == ["/x/ign-transport-service", "-s", "/a"]
    monkeypatch.setattr(gz, "TRANSPORT_TOOLS", {})
    gz._run(["service", "-s", "/a"], 1.0)
    assert seen["cmd"][1:] == ["service", "-s", "/a"]
