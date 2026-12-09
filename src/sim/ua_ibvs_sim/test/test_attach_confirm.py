"""D-102: the confirmed attach (Handshake target "attached", attach_and_confirm gate).

Budgets are those of config/fruit_startup.yaml (ready 15 s, ACK 15 s, retry 1 s,
8 requests), the ones the D-100 release and grasp_attach_node use.
"""
import json
from types import SimpleNamespace as NS

import pytest

from ua_ibvs_sim.grip_startup import Handshake, StartupConfig
from ua_ibvs_sim import gz_services as gz

CFG = StartupConfig(ready_timeout=15., ack_timeout=15., retry_period=1., max_requests=8)


def test_attach_target_ready_on_detached_then_acks_on_attached():
    h = Handshake(CFG, 0., target="attached")
    assert h.step(1., "detached")              # ready, first request
    assert h.phase == "WAIT_ATTACH_ACK"
    assert not h.step(1.5, "detached")         # not an ACK for an attach
    assert h.step(2., "detached")              # retry after the period
    h.step(2.4, "attached")
    assert h.phase == "ACTIVE"
    m = h.metrics(2.4)
    assert m["attach_requests"] == 2 and "detach_requests" not in m


def test_attach_ack_timeout_and_rejection_are_named_for_the_attach():
    h = Handshake(CFG, 0., target="attached")
    for n in range(200):
        h.step(n / 10, "detached")
    assert h.phase == "ATTACH_ACK_TIMEOUT" and h.requests == 8
    r = Handshake(CFG, 0., target="attached")
    r.step(1., "rejected")
    assert r.phase == "ATTACH_REJECTED_FAILED"


def test_detach_default_unchanged():
    h = Handshake(CFG, 0.)
    assert h.step(1., "attached") and h.phase == "WAIT_DETACH_ACK"
    assert "detach_requests" in h.metrics(1.)


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        Handshake(CFG, 0., target="welded")


class Clock:
    now = 0.

    def time(self):
        return self.now

    def sleep(self, dt):
        self.now += dt


def run_attach(monkeypatch, gate_open_until=float("inf"), ack_after=None):
    """Plugin ready (state `detached`) from t = 1 s; the weld forms ack_after s
    after the first request, or never. The fruit is in the jaw until
    gate_open_until."""
    clock, requests = Clock(), []

    class Proc:
        def __init__(self, *a, **kw):
            requests.append(clock.now)

        def poll(self):
            return 0

        def wait(self, **kw):
            return 0

    class Watch:
        proc = NS(poll=lambda: None)

        def drain(self):
            if ack_after is not None and requests and clock.now >= requests[0] + ack_after:
                return 'data: "detached"\ndata: "attached"'
            return 'data: "detached"' if clock.now >= 1. else ''

    def gate():
        return None if clock.now < gate_open_until else "fruit left the jaw"
    monkeypatch.setattr(gz, "GZ_BIN", "ign")
    monkeypatch.setattr(gz.time, "monotonic", clock.time)
    monkeypatch.setattr(gz.time, "sleep", clock.sleep)
    monkeypatch.setattr(gz.subprocess, "Popen", Proc)
    ok, detail = gz.attach_and_confirm("/a", "/s", watch=Watch(), gate=gate)
    return ok, json.loads(detail), requests


def test_attach_confirmed_after_ack(monkeypatch):
    ok, m, req = run_attach(monkeypatch, ack_after=1.5)
    assert ok and m["outcome"] == "ACTIVE" and m["attach_requests"] == 2
    assert m["attach_topic"] == "/a" and m["gate_reason"] is None


def test_gate_closed_from_the_start_sends_nothing(monkeypatch):
    ok, m, req = run_attach(monkeypatch, gate_open_until=0.)
    assert not ok and m["outcome"] == "ATTACH_GATED"
    assert req == [] and m["attach_requests"] == 0
    assert m["gate_reason"] == "fruit left the jaw"


def test_gate_stops_retries_once_the_fruit_has_left(monkeypatch):
    ok, m, req = run_attach(monkeypatch, gate_open_until=2.5)
    assert not ok and m["outcome"] == "ATTACH_GATED"
    assert len(req) == 2 and max(req) < 2.5    # requests at ~1 s and ~2 s only


def test_requests_wall_records_every_send(monkeypatch):
    """D-104: one [sent, exited, rc, killed] row per request actually sent."""
    ok, m, req = run_attach(monkeypatch, ack_after=1.5)
    assert len(m["requests_wall"]) == m["attach_requests"] == len(req)
    sent = [r[0] for r in m["requests_wall"]]
    assert sent == sorted(sent) and all(r[2] == 0 and r[3] is False for r in m["requests_wall"])
    ok, m, req = run_attach(monkeypatch, gate_open_until=0.)
    assert m["requests_wall"] == []


class FakeHelper:
    """D-106 WeldPublisher stand-in: not connected for the first `unconnected`
    publishes, then connected and published."""
    broken = None

    def __init__(self, clock, unconnected=1):
        self.clock, self.left, self.sent, self.adv = clock, unconnected, [], []

    def advertise(self, topic):
        self.adv.append(topic)
        return False

    def publish(self, topic):
        if self.left > 0:
            self.left -= 1
            return (False, False)
        self.sent.append(self.clock.now)
        return (True, True)


def run_persistent(monkeypatch, unconnected=1, ack_after=0.2):
    clock = Clock()
    helper = FakeHelper(clock, unconnected)

    class Watch:
        proc = NS(poll=lambda: None)

        def drain(self):
            if helper.sent and clock.now >= helper.sent[0] + ack_after:
                return 'data: "attached"'
            return 'data: "detached"' if clock.now >= 1. else ''

    def no_cli(*a, **kw):
        raise AssertionError("the CLI must not be used in persistent mode")
    monkeypatch.setattr(gz, "GZ_BIN", "ign")
    monkeypatch.setattr(gz, "WELD_PUBLISHER", "persistent")
    monkeypatch.setattr(gz, "weld_publisher", lambda: helper)
    monkeypatch.setattr(gz.time, "monotonic", clock.time)
    monkeypatch.setattr(gz.time, "sleep", clock.sleep)
    monkeypatch.setattr(gz.subprocess, "Popen", no_cli)
    ok, detail = gz.attach_and_confirm("/a", "/s", watch=Watch())
    return ok, json.loads(detail), helper


def test_persistent_publishes_once_connected_and_counts_only_sent(monkeypatch):
    ok, m, h = run_persistent(monkeypatch, unconnected=1)
    assert ok and m["outcome"] == "ACTIVE" and m["publisher"] == "persistent"
    assert h.adv == ["/a"]                       # advertised before readiness
    assert m["attach_requests"] == 1 == len(h.sent) == len(m["requests_wall"])
    assert m["unconnected_attempts"] == 1
    assert m["requests_wall"][0][2] == 0 and m["requests_wall"][0][3] is False


def test_persistent_never_connected_times_out_with_no_request(monkeypatch):
    ok, m, h = run_persistent(monkeypatch, unconnected=10 ** 6)
    assert not ok and m["outcome"] == "ATTACH_ACK_TIMEOUT"
    assert m["attach_requests"] == 0 and h.sent == [] and m["unconnected_attempts"] > 0


def test_set_weld_publisher_rejects_unknown_mode():
    with pytest.raises(ValueError):
        gz.set_weld_publisher("udp")


def test_weld_publisher_client_against_the_real_helper():
    """D-106: the protocol round trip with the built helper; no subscriber on
    the topic, so nothing may be published."""
    w = gz.WeldPublisher()
    if w.broken and "failed to start" in w.broken:
        pytest.skip("weld_command_publisher not built: %s" % w.broken)
    try:
        assert w.broken is None
        assert w.advertise("/d106/test/attach_%d" % id(w)) is False
        assert w.publish("/d106/test/attach_%d" % id(w)) == (False, False)
    finally:
        w.close()
