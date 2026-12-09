"""Gazebo Fortress world services, as used by the experiment harness.

WHY THIS MODULE EXISTS
----------------------
Gazebo Classic exposed its world control as ROS services under /gazebo/*, and
gazebo_msgs gave them ROS types. Fortress does not: the simulator speaks
gz-transport, and its services take Ignition protobuf types that have no ROS
counterpart. ros_gz_bridge bridges TOPICS well but only a small, fixed set of
services, none of which covers spawn / set-pose / wrench / light.

So the harness talks to the simulator through the `ign service` CLI, which is
installed with Fortress and speaks the protobufs natively. That is slower than
an in-process call -- tens of milliseconds -- which is why nothing here is on
the control path. Every caller is scene setup or a disturbance event scheduled
at whole-tenths of a second.

    Classic                            Fortress
    -------------------------------    -----------------------------------
    /gazebo/spawn_sdf_model            /world/<w>/create
    /gazebo/delete_model               /world/<w>/remove
    /gazebo/set_model_state            /world/<w>/set_pose
    /gazebo/pause_physics              /world/<w>/control  (pause: true)
    /gazebo/unpause_physics            /world/<w>/control  (pause: false)
    /gazebo/apply_body_wrench          topic /world/<w>/wrench/persistent
    /gazebo/set_light_properties       /world/<w>/light_config
    /gazebo/get_link_state             topic /world/<w>/dynamic_pose/info
    /gazebo/set_model_configuration    NO EQUIVALENT -- see set_joint_positions

Every call returns (ok, detail) and NEVER raises on a simulator-side failure:
a disturbance that did not happen must be reported and recorded, not allowed
to abort an episode halfway and leave a truncated result file.

See docs/migration/ROS2_PORT.md M-16.
"""
import collections
import os
import json
import re

from .grip_startup import Handshake, StartupConfig, latest_state
import shutil
import signal
import subprocess
import time

# `ign` under Fortress; `gz` from Garden onward. Resolved once so a message can
# say which is missing rather than failing with FileNotFoundError.
GZ_BIN = "ign" if shutil.which("ign") else ("gz" if shutil.which("gz") else None)

DEFAULT_TIMEOUT_MS = 3000

# `ign service` / `ign topic` start a Ruby wrapper that then execs the real
# transport tool. MEASURED (fruit_v4_ab, 4 servers, load ~12): the wrapper
# adds ~0.5 s wall and ~0.46 CPU s to EVERY call (0.70 vs 0.25 CPU s), and the
# bench makes several per trial; under load that is what times out. The tool
# path is DERIVED the way the wrapper derives it (the transport YAML names the
# Ruby file, whose COMMANDS table gives the path relative to itself), never
# transcribed. UA_GZ_DIRECT=0 restores the wrapper.
DIRECT = os.environ.get("UA_GZ_DIRECT", "1") != "0"


def _derive_transport_tools(share_dirs=("/usr/share/ignition", "/usr/share/gz")):
    """{"service": path, "topic": path} from the installed transport CLI
    description, or {} if it cannot be derived (the wrapper is used then)."""
    for d in share_dirs:
        try:
            names = sorted(n for n in os.listdir(d) if re.fullmatch(r"transport\d+\.yaml", n))
        except OSError:
            continue
        for n in reversed(names):
            try:
                txt = open(os.path.join(d, n)).read()
            except OSError:
                continue
            m = re.search(r"^library_path:\s*(\S+)", txt, re.M)
            if not m:
                continue
            rb = m.group(1) + ".rb"
            try:
                src = open(rb).read()
            except OSError:
                continue
            tools = {}
            for cmd, rel in re.findall(r'"(service|topic)"\s*=>\s*"([^"]+)"', src):
                path = os.path.normpath(os.path.join(os.path.dirname(rb), rel))
                if os.access(path, os.X_OK):
                    tools[cmd] = path
            if tools:
                return tools
    return {}


TRANSPORT_TOOLS = _derive_transport_tools() if DIRECT else {}


class GzUnavailable(RuntimeError):
    pass


def _run(args, timeout_s):
    """Run one `ign` command with a timeout that actually bites.

    `subprocess.run(..., timeout=)` IS NOT ENOUGH HERE, and assuming it was
    hung the acceptance suite indefinitely. /usr/bin/ign is a Ruby wrapper that
    execs the real tool as a CHILD, so on a timeout Python kills the wrapper
    and then blocks forever in communicate() waiting for stdout to close --
    which it never does, because the grandchild still holds the pipe. The
    symptom is a check that sits past its own wall-clock cap with no output.

    So the command runs in its own session and the whole PROCESS GROUP is
    killed on timeout, which closes the pipes and lets the read finish.
    """
    if GZ_BIN is None:
        raise GzUnavailable(
            "neither `ign` (Fortress) nor `gz` (Garden+) is on PATH; the "
            "simulator CLI is required for scene control")
    tool = TRANSPORT_TOOLS.get(args[0]) if args else None
    cmd = [tool] + args[1:] if tool else [GZ_BIN] + args
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            out, err = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:               # pragma: no cover
            out, err = "", ""
        return False, "timeout after %.1f s: %s" % (timeout_s, " ".join(args))
    out = (out or "").strip()
    err = (err or "").strip()
    if proc.returncode != 0:
        return False, "exit %d: %s" % (proc.returncode, err or out)
    # Ignition replies with a protobuf Boolean: `data: true`.
    if "data: false" in out:
        return False, "simulator refused the request: %s" % out
    return True, out


# `ign service` prints this and EXITS 0 when no reply arrives in --timeout.
# MEASURED (Fortress 6.18): `ign service -s /world/nope/create ... --timeout 500`
# -> "Service call timed out", rc=0. Without `strict` that is reported as
# success. Worse, the request may still be served LATER: under load the fruit
# bench saw a "successful" spawn land after its own remove ("Entity named
# [bs_00488] ... not found, so not removed") and leave a ghost model in the
# jaw. `strict` is opt-in so existing callers keep their behaviour.
TIMED_OUT = "Service call timed out"


#: per-process count of service calls by the service's last path element
#: (create, remove, set_pose_vector, info, ...): evidence for what a bench
#: trial costs the simulator (fruit_bench svc_* columns)
CALLS = collections.Counter()


def call(service, reqtype, reptype, req, timeout_ms=DEFAULT_TIMEOUT_MS, strict=False):
    """One `ign service` request. (ok, detail). strict: a timeout is a failure."""
    CALLS[service.rstrip("/").rsplit("/", 1)[-1]] += 1
    ok, out = _run(["service", "-s", service,
                    "--reqtype", reqtype, "--reptype", reptype,
                    "--timeout", str(int(timeout_ms)),
                    "--req", req],
                   timeout_s=max(1.0, timeout_ms / 1000.0 + 2.0))
    if strict and ok and TIMED_OUT in out:
        return False, "%s after %d ms: %s" % (TIMED_OUT, timeout_ms, service)
    return ok, out


# --------------------------------------------------------------------------
# world control
# --------------------------------------------------------------------------
def pause(world, paused=True, timeout_ms=DEFAULT_TIMEOUT_MS):
    return call("/world/%s/control" % world,
                "ignition.msgs.WorldControl", "ignition.msgs.Boolean",
                "pause: %s" % ("true" if paused else "false"), timeout_ms)


def step(world, n=1, timeout_ms=DEFAULT_TIMEOUT_MS):
    """Advance exactly n steps while paused. Deterministic settling uses this
    rather than a wall-clock sleep, which would step a variable amount."""
    return call("/world/%s/control" % world,
                "ignition.msgs.WorldControl", "ignition.msgs.Boolean",
                "pause: true, multi_step: %d" % int(n), timeout_ms)


# --------------------------------------------------------------------------
# entities
# --------------------------------------------------------------------------
def _pb_escape(text):
    """Escape a string for a protobuf TEXT-FORMAT quoted literal.

    THE BUG THIS FIXES WAS SILENT AND EXPENSIVE, so it is written down here.
    A protobuf text-format string literal CANNOT CONTAIN A RAW NEWLINE: the
    literal ends at the line break. The previous version of spawn_sdf
    interpolated the SDF raw, escaping only the quote character, which is
    correct for a single-line SDF and WRONG for every real one.

    What that looked like: `/world/<w>/create` accepted the malformed request
    and REPLIED `data: true`, and no entity was created. MEASURED on this
    machine with a 144-line fruit model -- the spawner logged four successful
    "hung fruit_00.." lines, the service returned true four times, and
    `/world/ibvs_bench/pose/info` listed 260 entities with not one fruit among
    them. A success reply that means nothing is worse than an error, and it is
    the same class of trap the development notes already records for wrenches addressed to
    a model that does not exist.

    Nothing in the workspace had caught it because every earlier caller passed
    either an SDF FILENAME (spawn_sdf_file, which sends a path) or a one-line
    string.
    """
    return (text.replace("\\", "\\\\")
                .replace('"', '\\"')
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t"))


def spawn_sdf(world, name, sdf, x=0.0, y=0.0, z=0.0, yaw=0.0,
              timeout_ms=10000, strict=False):
    """Spawn an SDF STRING. `allow_renaming: false` so a name collision is an
    error rather than a second entity with a suffix that nothing refers to.

    The SDF is escaped for protobuf text format -- see _pb_escape, and do not
    inline it again: a raw multi-line SDF here spawns nothing and reports
    success.
    """
    req = ('sdf: "%s", name: "%s", allow_renaming: false, '
           'pose: {position: {x: %.6f, y: %.6f, z: %.6f}, '
           'orientation: {z: %.6f, w: %.6f}}'
           % (_pb_escape(sdf), name, x, y, z,
              _sin_half(yaw), _cos_half(yaw)))
    return call("/world/%s/create" % world,
                "ignition.msgs.EntityFactory", "ignition.msgs.Boolean",
                req, timeout_ms, strict=strict)


def spawn_sdf_file(world, name, path, x=0.0, y=0.0, z=0.0, yaw=0.0,
                   timeout_ms=10000):
    req = ('sdf_filename: "%s", name: "%s", allow_renaming: false, '
           'pose: {position: {x: %.6f, y: %.6f, z: %.6f}, '
           'orientation: {z: %.6f, w: %.6f}}'
           % (path, name, x, y, z, _sin_half(yaw), _cos_half(yaw)))
    return call("/world/%s/create" % world,
                "ignition.msgs.EntityFactory", "ignition.msgs.Boolean",
                req, timeout_ms)


def remove(world, name, timeout_ms=DEFAULT_TIMEOUT_MS, strict=False):
    return call("/world/%s/remove" % world,
                "ignition.msgs.Entity", "ignition.msgs.Boolean",
                'name: "%s", type: MODEL' % name, timeout_ms, strict=strict)


def model_present(world, name, timeout_ms=DEFAULT_TIMEOUT_MS):
    """Full SceneBroadcaster snapshot: True/False, or None on query failure.

    Do not infer absence from an incremental dynamic-pose stream or silence.
    """
    ok, out = call('/world/%s/scene/info' % world, 'ignition.msgs.Empty',
                   'ignition.msgs.Scene', '', timeout_ms)
    if not ok:
        return None
    names = re.findall(r'\bname:\s*"([^"]*)"', out)
    # Fortress converts sdf::Scene; its Scene.name is commonly empty. Require
    # a populated scene (the arm/plant remain) rather than a world-name field.
    if not names or not re.search(r'\bmodel\s*\{', out):
        return None
    return name in names


def remove_confirmed(world, name, timeout_s):
    """Accepting /remove queues work; only absence in a full scene confirms it."""
    deadline = time.monotonic() + timeout_s
    ok, detail = remove(world, name, timeout_ms=max(1, int(timeout_s * 1000)))
    if not ok:
        return False, detail
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        present = model_present(world, name, timeout_ms=max(1, int(remaining * 1000)))
        if present is False:
            return True, 'absence confirmed by /world/%s/scene/info' % world
        time.sleep(min(.1, max(0., deadline - time.monotonic())))
    return False, 'REMOVE_CONFIRM_TIMEOUT after %.3f wall s; scene absence not proven' % timeout_s


def set_pose(world, name, x, y, z, yaw=0.0, timeout_ms=DEFAULT_TIMEOUT_MS):
    req = ('name: "%s", position: {x: %.6f, y: %.6f, z: %.6f}, '
           'orientation: {z: %.6f, w: %.6f}'
           % (name, x, y, z, _sin_half(yaw), _cos_half(yaw)))
    return call("/world/%s/set_pose" % world,
                "ignition.msgs.Pose", "ignition.msgs.Boolean", req, timeout_ms)


# --------------------------------------------------------------------------
# forces
# --------------------------------------------------------------------------
def apply_wrench(world, entity_name, force=(0.0, 0.0, 0.0),
                 torque=(0.0, 0.0, 0.0), timeout_ms=DEFAULT_TIMEOUT_MS):
    """Apply a PERSISTENT wrench to a link, held until replaced or cleared.

    THIS IS A TOPIC PUBLISH, NOT A SERVICE CALL, AND THAT WAS MEASURED.
    Fortress 6 has no /world/<w>/wrench service -- `ign service -l` on this
    install lists control, create, create_multiple, remove, set_pose,
    light_config, set_physics and no wrench of any kind; the wrench service
    arrives in Garden. What Fortress does provide is the world-level
    ApplyLinkWrench SYSTEM, which subscribes to
    /world/<w>/wrench/persistent and re-applies the last value on every
    update until it is replaced or cleared.

    That held-value behaviour is exactly what libgazebo_ros_force.so did under
    Classic, including the part that bites: SILENCE MEANS "KEEP PUSHING",
    never "stop". Callers must send an explicit zero, or clear_wrench().

    The wind loop does NOT come through here -- it publishes the bridged ROS
    topic at wind.rate_hz, because a subprocess per sample at 50 Hz is not
    viable. This entry point exists for one-off pushes such as the acceptance
    check's compliant-target probe. See docs/migration/ROS2_PORT.md M-17.
    """
    msg = ('entity {name: "%s" type: LINK} '
           'wrench {force {x: %.6f y: %.6f z: %.6f} '
           'torque {x: %.6f y: %.6f z: %.6f}}'
           % (entity_name, force[0], force[1], force[2],
              torque[0], torque[1], torque[2]))
    return _run(["topic", "-t", "/world/%s/wrench/persistent" % world,
                 "-m", "ignition.msgs.EntityWrench", "-p", msg],
                timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0))


def set_wrench(world, entity_name, force=(0.0, 0.0, 0.0),
               torque=(0.0, 0.0, 0.0), timeout_ms=DEFAULT_TIMEOUT_MS):
    """CLEAR, then apply. The only safe way to CHANGE a held wrench.

    PERSISTENT WRENCHES ACCUMULATE. They do not replace. MEASURED on this
    install, against the tomato_plant pedicel (k = 2.0 N m/rad, L = 0.035 m,
    so one 2.0 N wrench deflects the fruit by F*L^2/k = 1.225 mm):

        cleared            y = -0.000000 mm
        after 1 publish    y = -0.000000 mm    <- LOST to the discovery race
        after 2 publishes  y = +1.2497   mm    <- exactly one wrench
        after 3 publishes  y = +2.4931   mm    <- exactly TWO wrenches
        cleared            y = -0.000000 mm

    So every message adds another entry to the world's persistent list, and
    `clear` removes all of them. Re-publishing a changing force -- which is
    exactly what a wind process does -- therefore SUMS the whole history
    instead of replacing it, and at 50 Hz the fruit is torn off the plant
    within a second.

    This is the same trap the ROS 1 code hit through a different door: its
    note records that overlapping /gazebo/apply_body_wrench durations SUM, and
    that it had to set duration = 0.95/rate to stop them piling up.

    The second measured fact matters too: THE FIRST PUBLISH AFTER A CLEAR IS
    LOST. `ign topic -p` creates a publisher, sends one message and exits, and
    gz-transport discovery does not complete in that window. So this retries
    until the caller's verifier says it landed, or gives up and says so.
    """
    ok, detail = clear_wrench(world, entity_name, timeout_ms)
    if not ok:
        return ok, detail
    return apply_wrench(world, entity_name, force, torque, timeout_ms)


def clear_wrench(world, entity_name, repeats=2, timeout_ms=DEFAULT_TIMEOUT_MS):
    """Stop applying every persistent wrench on a link. Sent more than once.

    THIS REMOVES ALL ENTRIES for the entity, which is what makes it the only
    reliable way back to a known state -- see set_wrench for why persistent
    wrenches accumulate.

    IT IS PUBLISHED `repeats` TIMES, AND THAT IS NOT SUPERSTITION.
    `ign topic -p` creates a publisher, sends one message and exits. gz
    transport discovery does not reliably complete inside that window, so ANY
    single CLI publish can be dropped -- not merely the first one after start
    up. Measured cost of assuming otherwise: the acceptance check released a
    2.0 N wrench once, the message was lost, and the fruit sat at its static
    equilibrium of 1.25 mm for the whole settle window. That reads as "the
    pedicel does not restore", i.e. a correct spring-damper reported as broken,
    when in fact it was never let go.

    Clearing is idempotent -- clearing nothing is not an error -- so repeating
    it costs a few milliseconds and removes the failure mode entirely. The
    push side cannot use this trick, because there repetition ACCUMULATES; it
    verifies instead.
    """
    msg = 'name: "%s" type: LINK' % entity_name
    ok, detail = False, "no attempt made"
    for i in range(max(1, repeats)):
        ok, detail = _run(["topic", "-t", "/world/%s/wrench/clear" % world,
                           "-m", "ignition.msgs.Entity", "-p", msg],
                          timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0))
        if not ok:
            return ok, detail
        if i + 1 < max(1, repeats):
            time.sleep(0.05)
    return ok, detail


# --------------------------------------------------------------------------
# lighting
# --------------------------------------------------------------------------
def set_light_diffuse(world, light_name, r, g, b, a=1.0,
                      timeout_ms=DEFAULT_TIMEOUT_MS):
    req = ('name: "%s", diffuse: {r: %.4f, g: %.4f, b: %.4f, a: %.4f}'
           % (light_name, r, g, b, a))
    return call("/world/%s/light_config" % world,
                "ignition.msgs.Light", "ignition.msgs.Boolean", req, timeout_ms)


# --------------------------------------------------------------------------
# joints
# --------------------------------------------------------------------------
def set_joint_positions(*_a, **_kw):
    """Fortress has NO equivalent of /gazebo/set_model_configuration.

    Raising rather than silently doing nothing is deliberate: an episode that
    believes it randomised the arm's start pose, and did not, produces a whole
    condition's worth of results from one pose while claiming a distribution.

    The supported route is to command the joints through ros2_control and wait
    for them to arrive, which target_randomizer does. See M-18.
    """
    raise NotImplementedError(
        "Fortress has no set_model_configuration service; drive the joints "
        "through ros2_control instead (see target_randomizer.settle_to_pose)")


def _sin_half(yaw):
    import math
    return math.sin(0.5 * yaw)


def _cos_half(yaw):
    import math
    return math.cos(0.5 * yaw)


def world_ready(world, timeout_ms=DEFAULT_TIMEOUT_MS):
    """True once the world answers a control request.

    Replaces `rospy.wait_for_service("/gazebo/...")`. Waiting on the SERVICE is
    the right check under both simulators: it is up when it can be commanded,
    not when a process exists.
    """
    ok, _detail = call("/world/%s/control" % world,
                       "ignition.msgs.WorldControl", "ignition.msgs.Boolean",
                       "", timeout_ms)
    return ok


def link_pose(world, entity_name, timeout_ms=4000):
    """(x, y, z) of a link or model, read from the world's pose topic.

    Replaces /gazebo/get_link_state. Fortress publishes poses on
    /world/<w>/dynamic_pose/info (things that move) and /world/<w>/pose/info
    (everything, at a lower rate); both carry ignition.msgs.Pose_V, whose text
    form is a sequence of blocks naming each entity. Both are tried, dynamic
    first, because a fruit on a spring IS a moving entity and the dynamic
    topic is the one that updates fast enough to catch a transient peak.

    Returns None when the entity is not present in the sample, which the
    caller must treat as "not measured" rather than as zero displacement.
    """
    for topic in ("/world/%s/dynamic_pose/info" % world,
                  "/world/%s/pose/info" % world):
        ok, out = _run(["topic", "-e", "-t", topic, "-n", "1"],
                       timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0))
        if not ok or not out:
            continue
        pose = _parse_pose_v(out, entity_name)
        if pose is not None:
            return pose
    return None


def world_entities(world, timeout_ms=6000):
    """Every entity name the world publishes a pose for, as a set.

    Returns None -- NOT an empty set -- when the world does not answer. The
    distinction is the whole point: "the occluder is not in this world" and
    "the simulator did not reply" demand opposite responses from a caller, and
    collapsing them into an empty set is how a startup check comes to report a
    missing entity every time the world is merely slow to come up.

    pose/info is read rather than dynamic_pose/info: the latter carries only
    entities that are IN MOTION, and a parked occluder is by definition at
    rest. The same trap is documented in config/gz_bridge.yaml, where it once
    cost a failing acceptance check.
    """
    ok, out = _run(["topic", "-e", "-t", "/world/%s/pose/info" % world,
                    "-n", "1"],
                   timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0))
    if not ok or not out:
        return None
    names = set()
    for line in out.splitlines():
        t = line.strip()
        if t.startswith("name:"):
            names.add(t.split(":", 1)[1].strip().strip('"'))
    return names or None


def _parse_pose_v(text, entity_name):
    """Pull one entity's position out of an ignition.msgs.Pose_V text dump.

    The dump is a flat sequence of `pose { name: "x" position { ... } }`
    blocks. Parsed by scanning rather than with a protobuf dependency, because
    the only alternative -- linking python bindings for the Ignition messages
    -- is a build dependency for one diagnostic read.
    """
    lines = text.splitlines()
    target = '"%s"' % entity_name
    for i, line in enumerate(lines):
        if line.strip().startswith("name:") and target in line:
            # PROTOBUF OMITS ZERO-VALUED FIELDS. A fruit resting on the
            # optical axis prints `position { z: 0.38 }` with no x and no y at
            # all, so a parser that waits for all three never returns. Missing
            # means zero, which is what the wire format says.
            x = y = z = 0.0
            seen = False
            for j in range(i + 1, min(i + 40, len(lines))):
                t = lines[j].strip()
                if t.startswith("name:"):        # next entity; stop
                    break
                if t.startswith("orientation"):  # past the position block
                    break
                if t.startswith("x:"):
                    x, seen = float(t.split(":", 1)[1]), True
                elif t.startswith("y:"):
                    y, seen = float(t.split(":", 1)[1]), True
                elif t.startswith("z:"):
                    z, seen = float(t.split(":", 1)[1]), True
            if seen:
                return (x, y, z)
    return None


# --------------------------------------------------------------------------
# abscission: severing a fruit's pedicel
# --------------------------------------------------------------------------
class StateWatch:
    """Native Gazebo state listener. Process start is NOT readiness evidence.

    Readiness requires a complete current-state message. The carry plugin
    repeats state while a listener is connected, including after lost events.
    """

    def __init__(self, topic):
        self.topic = topic
        self.seen = ""
        self.proc = None
        if GZ_BIN is None:
            return
        self.proc = subprocess.Popen(
            [GZ_BIN, "topic", "-e", "-t", topic],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            os.set_blocking(self.proc.stdout.fileno(), False)
        except Exception:                                  # noqa: BLE001
            pass

    def drain(self):
        """Everything published on the topic since this watch was opened."""
        if self.proc is None:
            return self.seen
        try:
            chunk = self.proc.stdout.read()
        except Exception:                                  # noqa: BLE001
            chunk = None
        if chunk:
            self.seen = (self.seen + chunk)[-16384:]
        return self.seen

    def close(self):
        """Kill the whole GROUP, not just the Ruby wrapper.

        `_run`'s reason, one level up: /usr/bin/ign execs the real tool as a
        CHILD, so terminating the wrapper leaves the grandchild holding the
        pipe -- and a blocking read after it can hang forever, inside scene
        setup, with no timeout anywhere above it.
        """
        if self.proc is None:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                self.proc.kill()
            except Exception:                              # noqa: BLE001
                pass
        try:
            self.proc.wait(timeout=5.0)
        except Exception:                                  # noqa: BLE001
            pass
        self.proc = None


def watch_state(topic):
    """Open a StateWatch on `topic`. Open it BEFORE spawning the publisher."""
    return StateWatch(topic)


# D-106: how weld commands are published. "cli" = one `ign topic -p` run per
# request (D-100..D-105). "persistent" = WeldPublisher: one long-lived
# gz-transport publisher per topic (harvest_gazebo_plugins
# weld_command_publisher), publishing only once the plugin's subscriber is
# connected. MEASURED PP20 it7 (D-105): a CLI run took 1.9 s wall (median)
# and 52-53 % of them delivered nothing. Set per process by the node
# (`weld_publisher` parameter) through set_weld_publisher().
WELD_PUBLISHER = "cli"
_weld_pub = None


def set_weld_publisher(mode):
    global WELD_PUBLISHER
    if mode not in ("cli", "persistent"):
        raise ValueError("weld_publisher must be cli or persistent, not %r" % mode)
    WELD_PUBLISHER = mode


class WeldPublisher:
    """Client of weld_command_publisher (stdin/stdout line protocol, see its
    source). Thread-safe; `broken` (with the reason) once the helper is
    missing, dies or stops answering within reply_timeout_s, after which the
    caller falls back to the CLI."""

    def __init__(self, exe=None, reply_timeout_s=2.0):
        import threading
        self.lock = threading.Lock()
        self.reply_timeout_s = reply_timeout_s
        self.broken = None
        self.proc = None
        try:
            if exe is None:
                from ament_index_python.packages import get_package_prefix
                exe = os.path.join(get_package_prefix("harvest_gazebo_plugins"), "lib",
                                   "harvest_gazebo_plugins", "weld_command_publisher")
            self.proc = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                         start_new_session=True)
            line = self._readline()
            if line != "READY":
                self._break("helper did not report READY (got %r)" % line)
        except Exception as exc:                      # noqa: BLE001
            self._break("helper failed to start: %s" % exc)

    def _break(self, why):
        self.broken = why
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _readline(self):
        import select
        r, _, _ = select.select([self.proc.stdout], [], [], self.reply_timeout_s)
        if not r:
            return None
        return self.proc.stdout.readline().strip()

    def _cmd(self, verb, topic):
        with self.lock:
            if self.broken:
                return None
            try:
                self.proc.stdin.write("%s %s\n" % (verb, topic))
                self.proc.stdin.flush()
                line = self._readline()
            except (OSError, ValueError) as exc:
                self._break("helper I/O failed: %s" % exc)
                return None
            parts = (line or "").split()
            if len(parts) < 3 or parts[0] != verb or parts[1] != topic:
                self._break("helper reply %r to %s %s" % (line, verb, topic))
                return None
            return [p == "1" for p in parts[2:]]

    def advertise(self, topic):
        """Advertise early (discovery overlaps the readiness wait); True if connected."""
        r = self._cmd("ADV", topic)
        return None if r is None else r[0]

    def publish(self, topic):
        """(connected, published), or None if the helper is broken."""
        r = self._cmd("PUB", topic)
        return None if r is None else (r[0], r[1] if len(r) > 1 else False)

    def close(self):
        self._break("closed")


def weld_publisher():
    """The process's WeldPublisher, started on first use."""
    global _weld_pub
    if _weld_pub is None:
        _weld_pub = WeldPublisher()
    return _weld_pub


def sever_and_confirm(detach_topic, state_topic, timeout_s=15.0, repeats=8,
                      watch=None, ready_timeout_s=15.0, retry_period_s=1.0,
                      metrics=None, on_transition=None, stopped=lambda: False):
    """READY -> request -> ACK, with independent monotonic wall budgets.

    Real plugin state proves command initialization and the state return path.
    All retries happen AFTER readiness; detached is the only successful ACK.
    ``timeout_s`` remains the legacy argument name for the ACK budget only.
    Native Empty/StringMsg transport is used, not ROS/DDS topic QoS.
    """
    return _command_and_confirm(detach_topic, state_topic, "detached", timeout_s,
                                repeats, watch, ready_timeout_s, retry_period_s,
                                metrics, on_transition, stopped, None)


def attach_and_confirm(attach_topic, state_topic, timeout_s=15.0, repeats=8,
                       watch=None, ready_timeout_s=15.0, retry_period_s=1.0,
                       metrics=None, stopped=lambda: False, gate=None):
    """D-102: the attach twin of sever_and_confirm; `attached` is the only ACK.

    D-101: the blind `attach` (three one-shot publishes) left 9 of 68 grasps
    with no weld at all -- the plugin never reported `attached` -- and those
    were 3 of the 4 carry losses. Attach is NOT idempotent in effect: it welds
    the two links AT THEIR CURRENT OFFSET (see `attach`), so a retry after the
    fruit has left the jaw would weld a fallen fruit to it. `gate()` is
    therefore asked before EVERY request; a non-None return is the reason no
    request may be sent, and the handshake ends as ATTACH_GATED with it.
    """
    return _command_and_confirm(attach_topic, state_topic, "attached", timeout_s,
                                repeats, watch, ready_timeout_s, retry_period_s,
                                metrics, None, stopped, gate)


def _command_and_confirm(cmd_topic, state_topic, target, timeout_s, repeats,
                         watch, ready_timeout_s, retry_period_s, metrics,
                         on_transition, stopped, gate):
    config = StartupConfig(ready_timeout_s, timeout_s, retry_period_s, repeats)
    t_start = time.monotonic()
    machine = Handshake(config, t_start, target=target)
    # D-104: per-request wall record [sent, CLI exited (None: still running),
    # return code, killed at the end] in s from the start. D-103 found no first
    # request acknowledged within the 1.0 s retry in 112 handshakes; the it7
    # probe saw ONE message on the wire per handshake of 2-4 requests. This
    # separates a lost publish (CLI exited 0, no ACK) from one still in flight.
    req_log = []
    # D-106: persistent publisher; advertised now so discovery overlaps the
    # readiness wait. Requests not sent for want of a connection are counted
    # separately (they are not requests: nothing was published).
    helper = weld_publisher() if WELD_PUBLISHER == "persistent" else None
    if helper is not None and not helper.broken:
        helper.advertise(cmd_topic)
    unconnected = 0
    cli_recs = []           # the req_log rows of CLI requests, parallel to pubs
    own = watch is None
    pubs = []
    publish_errors = []
    gate_reason = None
    previous = None
    if own:
        watch = watch_state(state_topic)
    try:
        while not machine.done:
            now = time.monotonic()
            if GZ_BIN is None or watch.proc is None:
                machine.finish("PLUGIN_READY_FAILED", now)
            elif watch.proc.poll() is not None:
                machine.finish("STATE_WATCH_FAILED", now)
            elif stopped():
                machine.finish("CANCELLED", now)
            else:
                send = machine.step(now, latest_state(watch.drain()))
                if send and gate is not None:
                    gate_reason = gate()
                    if gate_reason is not None:
                        machine.requests -= 1       # never sent
                        machine.finish(machine.verb + "_GATED", now)
                        send = False
                if send and helper is not None and not helper.broken:
                    r = helper.publish(cmd_topic)
                    if r is not None:
                        connected, published = r
                        if published:
                            t_done = time.monotonic()
                            req_log.append([round(now - t_start, 3), round(t_done - t_start, 3),
                                            0, False])
                        else:
                            # not connected (or a failed publish): nothing sent
                            machine.requests -= 1
                            machine.next_request = now
                            unconnected += 1
                        send = False
                if send:
                    try:
                        # Bounded retries. At most max_requests subprocesses
                        # per command; only one fruit initializes at a time.
                        cli_recs.append([round(now - t_start, 3), None, None, False])
                        req_log.append(cli_recs[-1])
                        pubs.append(subprocess.Popen(
                            [GZ_BIN, "topic", "-t", cmd_topic,
                             "-m", "ignition.msgs.Empty", "-p", ""],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, start_new_session=True))
                    except OSError as exc:
                        publish_errors.append(str(exc))
                        machine.finish(machine.verb + "_PUBLISH_FAILED", now)
            for pr, rec in zip(pubs, cli_recs):
                if rec[1] is None:
                    rc = pr.poll()
                    if rc is not None:
                        rec[1], rec[2] = round(time.monotonic() - t_start, 3), rc
            if machine.phase != previous:
                if on_transition:
                    on_transition(machine.phase, machine.metrics(now))
                previous = machine.phase
            if not machine.done:
                time.sleep(min(0.05, retry_period_s))
    finally:
        for pr, rec in zip(pubs, cli_recs):
            try:
                if pr.poll() is None:
                    rec[3] = True
                    os.killpg(os.getpgid(pr.pid), signal.SIGKILL)
                pr.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if own:
            watch.close()
    result = machine.metrics(time.monotonic())
    result.update(ready_timeout_wall_s=ready_timeout_s,
                  ack_timeout_wall_s=timeout_s, publish_errors=publish_errors,
                  state_topic=state_topic, requests_wall=req_log,
                  publisher=("persistent" if helper is not None and not helper.broken
                             else "cli" if helper is None else "cli (helper broken: %s)" % helper.broken),
                  unconnected_attempts=unconnected)
    result[("detach" if target == "detached" else "attach") + "_topic"] = cmd_topic
    if gate is not None:
        result["gate_reason"] = gate_reason
    if metrics is not None:
        metrics.update(result)
    return machine.phase == "ACTIVE", json.dumps(result, sort_keys=True)


def attach(topic, repeats=3, timeout_ms=DEFAULT_TIMEOUT_MS):
    """Re-form one DetachableJoint by publishing on its attach topic.

    WHAT ATTACH ACTUALLY DOES, because it is not the inverse of detach.
    It creates a fixed joint AT THE TWO LINKS' CURRENT RELATIVE POSE. It does
    not move either body and it does not restore any earlier pose or velocity.

    That is exactly the semantics a GRASP needs -- the fruit is already sitting
    between the jaws when the weld forms, so welding it where it is IS the
    grasp -- and exactly why it is the wrong tool for a scene reset, which is
    what models/tomato_fruit/model.sdf.template's comment is about: re-attaching
    a fallen fruit welds it to the plant lying on the floor.

    MEASURED on this machine (gz-sim 6.18.0), two-body probe, 20 N applied for
    4 s: free body displaced 1845.9 m, re-attached body displaced 0.0 m with a
    bit-identical pose. The weld is rigid, not stiff-but-compliant.

    REPEATED like detach, and for the same gz-transport discovery reason. The
    plugin logs "Already attached" and ignores a duplicate, so repeating is
    safe -- but UNLIKE detach this is NOT self-verifying, because a lost attach
    leaves a fruit that merely LOOKS held while friction carries it. Callers
    must verify the weld held (grasp_attach_node does, by watching the
    jaw->fruit transform stop changing).
    """
    ok, detail = False, "no attempt made"
    for i in range(max(1, repeats)):
        ok, detail = _run(["topic", "-t", topic,
                           "-m", "ignition.msgs.Empty", "-p", ""],
                          timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0))
        if not ok:
            return ok, detail
        if i + 1 < max(1, repeats):
            time.sleep(0.05)
    return ok, detail


def detach(topic, repeats=3, timeout_ms=DEFAULT_TIMEOUT_MS):
    """Sever one DetachableJoint by publishing on its detach topic.

    NEW IN THE ROS 2 STACK, and it replaces a whole node's worth of machinery.
    Under Classic there was no breakable joint and no detachable-joint plugin,
    so `abscission_node.py` integrated a spring-damper in Python and applied it
    through libgazebo_ros_force.so; "detaching" meant that node choosing to
    stop pushing. Fortress ships `ignition-gazebo6-detachable-joint-system`
    (VERIFIED present at /usr/lib/aarch64-linux-gnu/ign-gazebo-6/plugins/), so
    the joint is real and severing it is one message. See ROS2_PORT.md M-30.

    REPEATED, FOR THE SAME REASON clear_wrench IS. `ign topic -p` creates a
    publisher, sends one message and exits, and gz transport discovery does
    not reliably complete inside that window -- ANY single CLI publish can be
    dropped. Detaching is IDEMPOTENT (severing an already-severed joint is a
    no-op), so this is safe to repeat and is the same trick clear_wrench uses.
    The wrench PUSH side cannot use it because there repetition accumulates;
    there, the effect is verified instead.

    CORRECTION. This docstring used to assert "Fortress has no re-attach".
    That is FALSE on this machine and the claim is withdrawn: gz-sim 6.18.0's
    DetachableJoint reads <attach_topic> as well as <detach_topic> and
    <output_topic>. MEASURED here with a two-body probe -- a body detached and
    then re-attached did not move at all under a 20 N load held for 4 s
    (displacement 0.0 m, bit-identical pose), where the same body free moved
    1845.9 m. See `attach()` below and models/tomato_fruit/model.sdf.template,
    which had it right.

    A LOST DETACH IS NOT SILENT DOWNSTREAM, but it is badly disguised: the
    fruit stays on the plant, the gripper drags it to the end of the pedicel's
    travel, and the run reports "grasped but it ended 0.31 m from the drop
    point" -- a placement error, not an attachment failure. Callers should
    still verify (abscission_node does, by watching the fruit separate) rather
    than trust the return value alone.
    """
    ok, detail = False, "no attempt made"
    for i in range(max(1, repeats)):
        ok, detail = _run(["topic", "-t", topic,
                           "-m", "ignition.msgs.Empty", "-p", ""],
                          timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0))
        if not ok:
            return ok, detail
        if i + 1 < max(1, repeats):
            time.sleep(0.05)
    return ok, detail
