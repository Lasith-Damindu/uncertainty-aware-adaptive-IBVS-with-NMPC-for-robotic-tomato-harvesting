#!/usr/bin/env python3
"""Start and stop an rclpy node so that Ctrl-C is a CLEAN EXIT, not a crash.

THE DEFECT THIS REMOVES, AND IT IS REPRODUCIBLE OUTSIDE THIS WORKSPACE
======================================================================
Every node here used the textbook shape:

    rclpy.init(args=args)
    node = X()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

On SIGINT that shape does NOT raise KeyboardInterrupt. rclpy installs its own
SIGINT handler, and that handler shuts the context down FROM INSIDE THE SIGNAL,
while `spin` may be part-way through taking a message. The take then runs
against a handle that has just been invalidated and pybind11 raises, before any
exception rclpy defines exists to be caught:

    File ".../rclpy/executors.py", line 400, in _take_subscription
      msg_info = sub.handle.take_message(sub.msg_type, sub.raw)
    RuntimeError: Unable to convert call argument to Python object
                  (compile in debug mode for details)

MEASURED, in a 12-line reproduction with no workspace code in it at all -- one
publisher of a large message at 500 Hz, one subscriber, SIGINT after 4 s:

    the textbook shape (`except KeyboardInterrupt`)          6 of 6 exit 1
    + `except ExternalShutdownException` (the usual advice)  4 of 4 exit 1
    this module's shape                                      4 of 4 exit 0

The middle row is the important one: catching `ExternalShutdownException`, which
is what every ROS 2 answer to this traceback recommends, DOES NOT HELP, because
the RuntimeError is raised instead of it and not after it.

So the signal is taken by US, not by rclpy, and the context is shut down from
the main loop BETWEEN spins, when no take is in flight. That is the whole fix.

WHAT IT COST BEFORE IT WAS FIXED. Every node in the pipeline exited 1 on every
ordinary teardown, so `ros2 launch` reported 14 x "process has died" per clean
Ctrl-C. A real death and a normal shutdown were therefore indistinguishable in
the logs -- which is exactly the class of failure this workspace's conventions
exist to prevent (the development notes: never a bare verdict). Any node whose `finally`
does real work -- `pipeline_recorder_node.write()` writes the run workbook --
was also running that work from inside a crash path.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions

#: Set by our handlers, read by `spin`. A list rather than a bool because a
#: signal handler may not rebind a module global safely on every interpreter.
_STOP = []


def init(args=None):
    """`rclpy.init` with rclpy's own signal handling DISABLED.

    SignalHandlerOptions.NO is the load-bearing argument. With rclpy's handler
    installed, no arrangement of try/except in the caller can make Ctrl-C
    clean, because the context is torn down inside the signal itself.
    """
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    del _STOP[:]
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):      # not the main thread; caller's own
            pass


def _on_signal(_signum, _frame):
    # ONLY sets a flag. Anything that touches the rclpy context from in here
    # reintroduces exactly the race this module exists to remove.
    _STOP.append(1)


def spin_executor(executor, timeout_sec=0.1):
    """Drive a CALLER'S executor until a signal arrives or the context goes down.

    For the two nodes whose executor choice is load-bearing and must not be
    replaced by this module: `grasp_sequencer_node` and `grasp_attach_node`
    both need a MultiThreadedExecutor (each has a callback that BLOCKS while
    other subscriptions must keep being served; their own comments record what
    a single-threaded one starved). Looping `spin_once` here is what
    `Executor.spin` does internally, so behaviour is unchanged -- only the exit
    condition moves out of the signal handler.
    """
    while rclpy.ok() and not _STOP:
        try:
            executor.spin_once(timeout_sec=timeout_sec)
        except ExternalShutdownException:
            break


def spin(node, timeout_sec=0.1):
    """Spin `node` until a signal arrives or the context goes down.

    Returns normally in both cases -- a caller's `finally` is the place for
    shutdown work, and it now runs on the ordinary path rather than out of an
    exception. `timeout_sec` bounds how long a signal waits to be noticed.

    One executor for the whole run, not one per iteration: `rclpy.spin_once`
    builds and discards a SingleThreadedExecutor on every call, which at 10 Hz
    is thousands of executors over a run.
    """
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    try:
        spin_executor(ex, timeout_sec)
    finally:
        try:
            ex.remove_node(node)
        except Exception:                                   # noqa: BLE001
            pass
        try:
            ex.shutdown()
        except Exception:                                   # noqa: BLE001
            pass


def stopped():
    """True if a signal has been received. For nodes with their own loop."""
    return bool(_STOP)
