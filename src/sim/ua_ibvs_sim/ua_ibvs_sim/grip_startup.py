"""Bounded spawn-time carry-weld handshake; no ROS or Gazebo dependency.

Readiness and operation budgets are monotonic WALL time. They bound startup
when Gazebo/clock stops; they are not simulated mechanism-latency measurements.
"""
from dataclasses import dataclass
import math
import re


def latest_state(text):
    """Parse complete StringMsg fields, never substring-match old transitions."""
    states = re.findall(r'\bdata:\s*"(attached|detached|failed|rejected)"', text)
    return states[-1] if states else None


@dataclass(frozen=True)
class StartupConfig:
    ready_timeout: float
    ack_timeout: float
    retry_period: float
    max_requests: int

    def __post_init__(self):
        for name in ("ready_timeout", "ack_timeout", "retry_period"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        if type(self.max_requests) is not int or self.max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        if self.retry_period >= self.ack_timeout:
            raise ValueError("retry_period must be below ack_timeout")


class Handshake:
    """READY -> request -> ACK for one carry-weld command.

    ``target`` is the plugin state that acknowledges the command: "detached"
    for a detach (the spawn-time and D-100 release use), "attached" for the
    D-102 confirmed attach. The plugin replays its CURRENT state, so an ACK
    lost once is recovered by the next replay without another request.
    """

    def __init__(self, config, now, target="detached"):
        if target not in ("attached", "detached"):
            raise ValueError("target must be 'attached' or 'detached'")
        self.target = target
        self.verb = "DETACH" if target == "detached" else "ATTACH"
        self.config = config
        self.started = now
        self.ready_at = None
        self.phase = "WAIT_PLUGIN_READY"
        self.requests = 0
        self.next_request = now
        self.finished_at = None
        self.last_state = None

    @property
    def done(self):
        return self.finished_at is not None

    def finish(self, phase, now):
        self.phase, self.finished_at = phase, now

    def step(self, now, state=None):
        """Return True only when a request should be sent, after a real state.

        The plugin subscribes to both commands before advertising state. An
        observed initial/current state proves that initialization and the
        subscriber return path work. CLI process existence proves neither.
        """
        if self.done:
            return False
        if state is not None:
            self.last_state = state
        if state in ("failed", "rejected"):
            self.finish(self.verb + "_REJECTED_FAILED", now)
            return False
        if self.phase == "WAIT_PLUGIN_READY":
            if now - self.started >= self.config.ready_timeout:
                self.finish("PLUGIN_READY_TIMEOUT", now)
                return False
            if state not in ("attached", "detached"):
                return False
            self.ready_at = now
            self.phase = "WAIT_%s_ACK" % self.verb
        if state == self.target:
            self.finish("ACTIVE", now)
            return False
        if now - self.ready_at >= self.config.ack_timeout:
            self.finish(self.verb + "_ACK_TIMEOUT", now)
            return False
        if self.requests < self.config.max_requests and now >= self.next_request:
            self.requests += 1
            self.next_request = now + self.config.retry_period
            return True
        return False

    def metrics(self, now):
        end = now if self.finished_at is None else self.finished_at
        return {"outcome": self.phase, self.verb.lower() + "_requests": self.requests,
                **dict(
                    ready_wall_s=(None if self.ready_at is None else
                                  self.ready_at - self.started),
                    ack_wall_s=(None if self.ready_at is None else
                                end - self.ready_at),
                    total_wall_s=end - self.started,
                    last_state=self.last_state,
                    ready_evidence="received_state" if self.ready_at is not None else None)}
