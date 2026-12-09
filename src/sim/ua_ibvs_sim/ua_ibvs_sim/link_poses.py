"""Ground-truth entity poses under Fortress: the replacement for `/gazebo/model_states`.

WHY THIS MODULE EXISTS
----------------------
Under Gazebo Classic every node that needed ground truth subscribed to
`gazebo_msgs/ModelStates` on `/gazebo/model_states` (or `LinkStates` on
`/gazebo/link_states`) and got, in one message, every entity's name, pose AND
TWIST. Fortress publishes neither topic and has no equivalent message. What it
publishes is `ignition.msgs.Pose_V`, which `ros_gz_bridge` carries as a
`tf2_msgs/TFMessage` -- poses only, no velocity, no name scoping.

Three consequences, all of which cost something, and all of which are handled
here once rather than in every node that used to read ModelStates:

1. **NO VELOCITY.** Pose_V carries no twist. The abscission spring's damping
   term needs one, so it is DIFFERENTIATED here from successive poses. That is
   a real deviation from the Classic behaviour and it is NOT free: the estimate
   is noisy at low pose rates and lags by half a sample. `velocity()` therefore
   reports the dt it differentiated over so a caller can reject a stale one,
   and returns None rather than a zero when it has only ever seen one sample --
   a fabricated zero velocity would silently delete the damping term and make
   the pedicel a pure spring, which rings forever.

2. **NAMES ARE FLATTENED.** Bridged from Pose_V the `header.frame_id` is EMPTY
   and `child_frame_id` is the BARE entity name, so a link called `fruit` in
   three different models arrives three times under the same name with nothing
   to tell them apart. See `check_sim._find_transform`, which recovers scoping
   from Pose_V's ordering. THIS MODULE DOES NOT TRY TO. It indexes by bare name
   and, when a name is ambiguous, says so at ERROR with the count -- because
   the pick-and-place pipeline addresses fruit as top-level MODELS with unique
   names (`fruit_00`, `fruit_01`, ...) precisely so that the ambiguity cannot
   arise. If it ever does, that is a scene-construction bug and it must be
   loud, not silently resolved to whichever entity came first.

3. **TWO TOPICS, AND BOTH ARE NEEDED.** MEASURED during the port and recorded
   in config/gz_bridge.yaml: `dynamic_pose/info` carries only entities that are
   IN MOTION, so a fruit hanging at rest -- exactly its state when a baseline
   is read -- never appears on it at all. `pose/info` carries everything, at a
   lower rate. This cache merges both: `pose/info` establishes that an entity
   exists and where it rests, `dynamic_pose/info` tracks it while it moves fast
   enough to matter. Subscribing to only one is a bug either way round.
"""
import math
import threading

from tf2_msgs.msg import TFMessage

#: The two bridged pose streams, in the order they are subscribed. Both are
#: required; see the module docstring, point 3.
POSE_TOPICS = ("/sim/link_poses_all", "/sim/link_poses")
# Dedicated, source-stamped streams selected only by oracle_batch.
ORACLE_POSE_TOPICS = ("/sim/oracle_link_poses_all", "/sim/oracle_link_poses")


class _Entry:
    __slots__ = ("pos", "quat", "t", "prev_pos", "prev_t", "seen")

    def __init__(self):
        self.pos = None
        self.quat = None
        self.t = None
        self.prev_pos = None
        self.prev_t = None
        self.seen = 0


class LinkPoseCache:
    """Latest ground-truth pose of every entity the simulator publishes.

    Constructed with an rclpy Node; it creates its own subscriptions on that
    node and is driven by that node's executor. It holds no timer of its own --
    everything it knows arrives on a callback.

        poses = LinkPoseCache(node)
        ...
        p = poses.position("fruit_03")          # (x, y, z) in WORLD, or None
        v, dt = poses.velocity("fruit_03")      # (vx, vy, vz), dt  or (None, 0)

    EVERY POSE IS IN THE WORLD FRAME. The arm's kinematics work in `base_link`,
    which sits `base_z_world` up the pedestal, so a caller comparing a fruit
    pose against a jaw position MUST subtract that offset. Getting this wrong
    is invisible -- both are 3-vectors of plausible magnitude -- so callers
    that mix the two frames say which is which at every use site.
    """

    def __init__(self, node, topics=POSE_TOPICS, qos_depth=50):
        self._node = node
        self._log = node.get_logger()
        self._lock = threading.Lock()
        self._entries = {}
        #: Names seen more than once in a SINGLE message. See docstring pt 2.
        self._ambiguous = set()
        self._msgs = 0
        self._subs = [
            node.create_subscription(TFMessage, t, self._on_poses, qos_depth)
            for t in topics
        ]

    # ------------------------------------------------------------- ingestion
    def _on_poses(self, msg):
        # Read the transform's source stamp, never the receipt/wall clock.
        # use_sim_time alone does not repair missing source headers; oracle
        # streams preserve the enclosing Pose_V tick in OraclePoseBridge.
        t = msg.transforms[0].header.stamp if msg.transforms else None
        if t is None:
            return
        now = t.sec + t.nanosec * 1e-9

        seen_here = set()
        with self._lock:
            self._msgs += 1
            for tr in msg.transforms:
                name = tr.child_frame_id.split("/")[-1]
                if name in seen_here:
                    self._ambiguous.add(name)
                seen_here.add(name)

                e = self._entries.get(name)
                if e is None:
                    e = self._entries[name] = _Entry()

                v = tr.transform.translation
                pos = (v.x, v.y, v.z)
                # Only advance the derivative history on a genuinely NEW stamp.
                # The two topics overlap, so the same pose arrives twice at the
                # same sim time; differentiating over dt=0 is a division by
                # zero, and differentiating over a re-sent identical sample
                # reports a spurious zero velocity for a moving body.
                if e.t is not None and now > e.t:
                    e.prev_pos, e.prev_t = e.pos, e.t
                e.pos, e.t = pos, now
                r = tr.transform.rotation
                e.quat = (r.x, r.y, r.z, r.w)
                e.seen += 1

    # ---------------------------------------------------------------- access
    def ready(self):
        """True once any pose at all has arrived.

        Deliberately NOT "the scene is loaded". `/clock` appearing is not a
        readiness signal (the development notes) and neither is this -- gate on the
        specific entity you need with `has()`, not on the stream existing.
        """
        with self._lock:
            return self._msgs > 0

    def has(self, name):
        with self._lock:
            return name in self._entries and self._entries[name].pos is not None

    def names(self):
        with self._lock:
            return sorted(self._entries)

    def position(self, name):
        """(x, y, z) in WORLD, or None if that entity has never been seen."""
        with self._lock:
            e = self._entries.get(name)
            if e is None or e.pos is None:
                return None
            self._warn_if_ambiguous(name)
            return e.pos

    def stamp(self, name):
        """Sim time the cached pose of `name` was received, or None.

        EXPOSED BECAUSE COMPARING TWO ENTITIES NEEDS IT. This cache merges two
        streams at different rates (module docstring, point 3), so two entities
        read back-to-back can carry poses from instants far apart -- a moving
        body rides the fast `dynamic_pose/info`, a resting one only the slow
        `pose/info`. Differencing those positions during fast motion measures
        the SAMPLE SKEW, not the geometry: at a 0.24 m/s jaw and 350 ms of skew
        it manufactures 84 mm of entirely fictional relative displacement.

        MEASURED: that is exactly how a rigid weld first read as an 83.7 mm
        drift here. Any caller differencing two entities must reject pairs
        whose stamps are far apart, the same way tomato_detector refuses a
        depth frame that is not co-stamped with its image.
        """
        with self._lock:
            e = self._entries.get(name)
            return None if e is None or e.pos is None else e.t

    def orientation(self, name):
        """(x, y, z, w) in WORLD, or None."""
        with self._lock:
            e = self._entries.get(name)
            return None if e is None else e.quat

    def velocity(self, name, max_dt=0.5):
        """((vx, vy, vz), dt) differentiated from successive poses.

        Returns (None, 0.0) when there is no usable pair -- either the entity
        has been seen only once, or the two samples are `max_dt` apart, which
        at this world's rates means the body was at rest and dropped off
        `dynamic_pose/info` in between. A caller must treat None as "unknown",
        NOT as zero: see the module docstring, point 1.
        """
        with self._lock:
            e = self._entries.get(name)
            if e is None or e.pos is None or e.prev_pos is None:
                return None, 0.0
            dt = e.t - e.prev_t
        if dt <= 0.0 or dt > max_dt:
            return None, dt
        return tuple((a - b) / dt for a, b in zip(e.pos, e.prev_pos)), dt

    def matching(self, prefix):
        """{name: position} for every entity whose bare name starts with prefix.

        This is what replaces ModelStates-scanning-for-`tomato_`. The fruit are
        top-level models with unique names, so a prefix scan over bare names is
        exact here -- which it would NOT be for links inside a model.
        """
        with self._lock:
            return {n: e.pos for n, e in self._entries.items()
                    if n.startswith(prefix) and e.pos is not None}

    def matching_stamped(self, prefix):
        """Atomic {name: (world position, sim source stamp)} observation."""
        with self._lock:
            return {n: (e.pos, e.t) for n, e in self._entries.items()
                    if n.startswith(prefix) and e.pos is not None and e.t is not None}

    def distance(self, a, b):
        """|a - b| in metres, or None if either is unknown."""
        pa, pb = self.position(a), self.position(b)
        if pa is None or pb is None:
            return None
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(pa, pb)))

    # ------------------------------------------------------------- internals
    def _warn_if_ambiguous(self, name):
        """Called with the lock held."""
        if name in self._ambiguous:
            self._ambiguous.discard(name)     # once per name, not per read
            self._log.error(
                "pose lookup %r is AMBIGUOUS: more than one entity published "
                "that bare name in a single Pose_V message. The bridge "
                "flattens scoping (header.frame_id is empty), so this returns "
                "whichever arrived LAST. Give the entity a unique top-level "
                "name -- the pick-and-place scene names fruit fruit_00.. for "
                "exactly this reason." % name)
