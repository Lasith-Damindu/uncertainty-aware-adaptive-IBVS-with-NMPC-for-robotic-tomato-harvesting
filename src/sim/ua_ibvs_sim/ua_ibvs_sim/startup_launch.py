"""Launch events for verified controller startup, shared by included launches."""
import math
import time

from launch import Event, EventHandler
from launch.actions import EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler, TimerAction
from launch.events import Shutdown


class ControllersReady(Event):
    name = 'ua_ibvs_sim.ControllersReady'


def on_success(actions, label):
    """A failed process must not start dependent control clients."""
    def exited(event, context):
        if context.is_shutdown:
            return []
        if event.returncode == 0:
            return list(actions)
        reason = '%s failed (exit=%s); controller-dependent startup stopped' % (label, event.returncode)
        return [LogInfo(msg=reason), EmitEvent(event=Shutdown(reason=reason))]
    return exited


def after_controllers_ready(actions, minimum_delay_s=0., now=time.monotonic):
    """Require activation AND the existing wall delay, without adding delays.

    Register before including bringup so even fast controller activation cannot
    race the handler. The wall delay starts when this launch gate is constructed,
    as the previous TimerAction did; activation may finish before or after
    that deadline. This event is internal to launch, not a new ROS protocol.
    """
    if not math.isfinite(minimum_delay_s) or minimum_delay_s < 0:
        raise ValueError('pipeline_delay_s must be finite and nonnegative')
    deadline = now() + minimum_delay_s
    def ready(context):
        remaining = deadline - now()
        if remaining <= 0:
            return list(actions)
        return [TimerAction(period=remaining, actions=list(actions))]
    return RegisterEventHandler(EventHandler(
        matcher=lambda event: isinstance(event, ControllersReady),
        entities=[OpaqueFunction(function=ready)], handle_once=True))
