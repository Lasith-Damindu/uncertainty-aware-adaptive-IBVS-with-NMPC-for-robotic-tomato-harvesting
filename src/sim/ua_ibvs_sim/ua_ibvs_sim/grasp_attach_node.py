"""Own the fruit<->gripper carry weld: attach on request, release on request.

WHAT THIS IS FOR. Once abscission severs the pedicel, nothing holds the fruit
but friction, and D-40 capped the grip force at the cultivar's non-bruising
6.0 N -- friction hold 2*mu*N = 8.16 N. That is enough to lift a 0.45 N fruit
and NOT enough to survive a fast transfer, so a picked fruit slides out of the
jaws under acceleration. This node welds it instead.

THE WELD IS THE SIMULATOR'S, NOT A KINEMATIC FAKE. It is a second
DetachableJoint per fruit (see models/tomato_fruit/model.sdf.template) whose
child is the jaw. MEASURED on gz-sim 6.18.0 with a two-body probe: 20 N held
for 4 s moved a re-attached body 0.0 m, bit-identical pose, where the same body
free travelled 1845.9 m. Nothing here moves a fruit by setting its pose, so
Gazebo remains the single source of truth for where every fruit is and RViz
cannot drift from it.

WHAT IT DELIBERATELY DOES NOT DO. It does not change the grip force, the
controller, or the tactile chain, and it does not engage until the sequencer
says the grasp already succeeded. D-40's result -- that a green fruit slips
before it abscises, which is the correct behaviour for a gripper held below the
bruising limit -- is measured on the way IN and is untouched. The weld only
guarantees the transfer. `rigid_carry:=false` disables it entirely so D-40 can
be reproduced. See D-42.

RELEASE IS EXPLICIT. A fruit is held until something asks for it back. Losing
contact does not release it, because contact loss is exactly the symptom this
node exists to prevent and treating it as a release would restore the bug.

VERIFICATION IS BY DRIFT, AND IT HAS TO BE. A lost attach is invisible from the
ROS side: the topic exists, the publish "succeeds", and friction carries the
fruit for a slow transfer. So after attaching, this node watches the jaw->fruit
offset. A real weld holds it constant to the millimetre; friction does not.
That same drift signal is what verify_grasp.py asserts on.
"""
import json
import math
import os
import threading
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from visual_servo_core import node_runtime as RT
from geometry_msgs.msg import Vector3
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64, String
from visualization_msgs.msg import Marker, MarkerArray

from ua_ibvs_msgs.srv import AttachFruit
from ua_ibvs_sim import gz_services
from ua_ibvs_sim.grasp_weld import grip_topics
from ua_ibvs_sim.grip_startup import latest_state
from ua_ibvs_sim.link_poses import LinkPoseCache


def sustained_drift(samples, persist_s):
    """D-95: the largest drift HELD for at least persist_s.

    `samples` is [(t, drift)] in time order. For each sample, the drift that
    held over [t, t + persist_s] is the minimum within that span; the result
    is the largest such minimum, or 0.0 when no span of persist_s is covered.
    A fruit that has left the jaw stays away, so its drift persists; a single
    bad pose pair does not (MEASURED PP20 iteration 2: three attaches read
    1.705-1.722 m with the fruit still in the jaw at the next stage, and the
    undo that followed put the carry on friction). Returns (held, raw_max,
    t_raw_max, n): the raw maximum, its time and the sample count are for
    the log.
    """
    if not samples:
        return 0.0, 0.0, None, 0
    ts = [t for t, _ in samples]
    ds = [d for _, d in samples]
    i_max = max(range(len(ds)), key=ds.__getitem__)
    held, j = 0.0, 0
    for i in range(len(ts)):
        j = max(j, i)
        while j < len(ts) and ts[j] - ts[i] < persist_s:
            j += 1
        if j >= len(ts):
            break
        held = max(held, min(ds[i:j + 1]))
    return held, ds[i_max], ts[i_max], len(ds)


class GraspAttachNode(Node):
    def __init__(self):
        super().__init__("grasp_attach")
        self._grp = ReentrantCallbackGroup()
        d = self.declare_parameter
        d("world", "ibvs_bench")
        d("arm_model", "robovam_sim")
        d("jaw_link", "jaw_center_link")
        #: Master switch. False leaves every weld severed and every attach
        #: request refused with a reason, which is the D-40 reproduction case:
        #: friction alone carries the fruit, or fails to.
        d("rigid_carry", True)
        #: How long to keep re-sending an attach before calling it failed, and
        #: how far the jaw->fruit offset may move before the weld is judged not
        #: to have taken. 3 mm is generous for a weld measured at 0.0 m.
        d("attach_timeout_s", 8.0)
        d("weld_tol_m", 0.003)
        #: D-95: drift must be HELD this long to count. A fruit that has left
        #: the jaw falls 0.5 g t^2 = 0.31 m in 0.25 s and stays away; one bad
        #: co-stamped pair lasts one pose period (~0.01 s at the measured
        #: 100+ pairs/s). 0 = the former rule (the single worst sample).
        d("drift_persist_s", 0.25)
        #: Largest stamp difference between the jaw and fruit poses that still
        #: counts as one measurement. 30 ms at this rig's jaw speeds is under a
        #: millimetre of apparent motion; anything looser measures skew.
        d("max_skew_s", 0.030)
        d("rate", 10.0)
        #: An attach with NO fruit named welds the fruit nearest the jaw, if it
        #: is within this distance. The sequencer verifies grasps from sensors
        #: only (readiness plan T1.1), so it cannot name the fruit; choosing it
        #: here from the pose stream is simulator plumbing, not a decision.
        #: Same quantity as grasp_sequencer's grasp_radius_m (pick_place passes
        #: both from one launch argument).
        d("attach_nearest_max_m", 0.06)
        #: D-102: send the attach through the READY -> request -> ACK handshake
        #: (same budgets as the D-100 release) and accept a weld only once the
        #: plugin reports `attached`. False = the D-95 blind attach.
        d("confirm_attach", True)
        # D-106: cli | persistent weld-command publisher (gz_services)
        d("weld_publisher", "cli")
        d("fruit_prefix", "fruit_")
        #: D-98: keep publishing /grasp/track this long after a release or an
        #: undo, so the record covers the fall, the settle AND the jaw leaving:
        #: place_release lasts ~1.5 s (MEASURED it3: t_scored - t_release
        #: 1.47-1.64 s), the jaw then holds ~2 s before return_intermediate
        #: moves it (pilot 2026-11-22: 132.5 -> 134.7 s), and t_return is
        #: 2.9-5.9 s (it3 metrics). 8 s spans 1.5 + 2.2 + 3.5 (median) with
        #: margin; the first value, 3 s, ended before the jaw moved (D-98
        #: amendment). 0 stops the track at the release.
        d("track_after_release_s", 8.0)
        #: D-100: open the weld-state watch (an `ign topic -e` subscriber on the
        #: fruit's grip state topic) for the track. False records poses only;
        #: it exists for the iteration-5 A/B of whether the watch itself makes
        #: the release detach fail (D-99: 10 of 54 releases left the weld on,
        #: 0 of 30 before D-98).
        d("track_weld_state", True)

        def p(n):
            return self.get_parameter(n).value

        self.world = p("world")
        # BARE names. config/gz_bridge.yaml flattens gz's scoping, so
        # LinkPoseCache is keyed on bare entity names -- `jaw_center_link`, not
        # `robovam_sim::jaw_center_link`, and `fruit_03` (a top-level model)
        # rather than its link, which is called `fruit` on every fruit and
        # would be ambiguous. See that module's _warn_if_ambiguous.
        self.jaw = p("jaw_link")
        self.enabled = bool(p("rigid_carry"))
        self.tol = float(p("weld_tol_m"))
        self.timeout = float(p("attach_timeout_s"))
        self.max_skew_s = float(p("max_skew_s"))
        self.persist_s = float(p("drift_persist_s"))
        self.nearest_max = float(p("attach_nearest_max_m"))
        self.fruit_prefix = p("fruit_prefix")
        self._skipped = 0
        self.track_after = float(p("track_after_release_s"))
        self.track_weld_state = bool(p("track_weld_state"))
        # D-100 (a): the release is a confirmed sever, with the SAME budgets as
        # fruit_field's startup sever (config/fruit_startup.yaml, one source):
        # wait for a real plugin state, repeat the detach every retry period up
        # to max requests, succeed only on `detached`. Wall-time budgets.
        with open(os.path.join(get_package_share_directory("ua_ibvs_sim"),
                               "config", "fruit_startup.yaml")) as fh:
            st = yaml.safe_load(fh)["/**"]["ros__parameters"]
        self.sever_ready_s = float(st["grip_plugin_ready_timeout_s"])
        self.sever_ack_s = float(st["grip_detach_ack_timeout_s"])
        self.sever_retry_s = float(st["grip_detach_retry_period_s"])
        self.sever_max = int(st["grip_detach_max_retries"])
        self.confirm_attach = bool(p("confirm_attach"))
        gz_services.set_weld_publisher(str(p("weld_publisher")))
        self._track = None           # D-98: the fruit whose attach/carry is recorded

        self.poses = LinkPoseCache(self)
        self._lock = threading.Lock()
        self.holding = None          # fruit name, or None
        self.last_attempt = None     # D-80: last fruit an attach was sent to
        # D-80: drift beyond which an unconfirmed weld is undone (the fruit
        # has left the jaw: GUI run 2 measured 1.70 m, a fruit thrown clear)
        self.declare_parameter("undo_drift_m", 0.05)
        self.undo_drift_m = float(self.get_parameter("undo_drift_m").value)
        self.ref = None              # jaw->fruit offset at attach, metres
        self.drift = 0.0             # current |offset - ref|
        self.peak = 0.0

        self.srv = self.create_service(
            AttachFruit, "/grasp/attach_fruit", self._on_request,
            callback_group=self._grp)
        self.pub_state = self.create_publisher(String, "/grasp/state", 1)
        self.pub_drift = self.create_publisher(Float64, "/grasp/drift_m", 1)
        self.pub_mk = self.create_publisher(MarkerArray, "/grasp/markers", 1)
        self.pub_track = self.create_publisher(String, "/grasp/track", 10)
        self.create_timer(1.0 / max(1e-6, float(p("rate"))), self._tick,
                          callback_group=self._grp)
        self.get_logger().info(
            "grasp_attach: rigid_carry=%s, weld to %s, tol %.4f m"
            % (self.enabled, self.jaw, self.tol))

    # ---------------------------------------------------------------- geometry
    def _offset(self, fruit):
        """jaw -> fruit vector, or None if the two poses are not CO-STAMPED.

        THE SKEW REJECTION IS THE WHOLE POINT OF THIS FUNCTION. LinkPoseCache
        merges `pose/info` (everything, slow) with `dynamic_pose/info` (moving
        entities only, fast), so the jaw and the fruit can carry poses from
        instants hundreds of milliseconds apart -- and differencing those during
        a fast sweep measures the skew, not the weld. MEASURED here: a weld the
        plugin reported as `attached`, and which held 20 N at 0.0 m in an
        isolated probe, read as 83.7 mm of "drift" purely from mismatched
        sample times.

        So a pair whose stamps differ by more than `max_skew_s` is not a small
        error to average away -- it is not a measurement at all, and it is
        returned as None rather than as a number that looks usable.
        """
        f = self.poses.position(fruit)
        j = self.poses.position(self.jaw)
        if f is None or j is None:
            return None
        tf_, tj = self.poses.stamp(fruit), self.poses.stamp(self.jaw)
        if tf_ is None or tj is None or abs(tf_ - tj) > self.max_skew_s:
            self._skipped += 1
            return None
        return (f[0] - j[0], f[1] - j[1], f[2] - j[2])

    # ----------------------------------------------------------------- service
    def _on_request(self, req, res):
        name = (req.fruit or "").strip()
        if req.attach:
            if not self.enabled:
                res.ok = False
                res.holding = self.holding or ""
                res.detail = ("rigid_carry:=false -- the weld is disabled on "
                              "purpose; friction alone carries the fruit "
                              "(D-40 reproduction). No attach was sent.")
                return res
            if not name:
                name, why = self._nearest_fruit()
                if name is None:
                    res.ok, res.holding = False, self.holding or ""
                    res.detail = "attach with no fruit named: %s" % why
                    return res
                self.get_logger().info("grasp_attach: no fruit named; %s" % why)
            res.ok, res.detail = self._attach(name)
            res.holding = self.holding or ""
            return res
        res.ok, res.detail = self._release(name or self.holding)
        res.holding = self.holding or ""
        return res

    def _nearest_fruit(self):
        """(name, why) of the fruit body nearest the jaw, or (None, why)."""
        jaw = self.poses.position(self.jaw)
        if jaw is None:
            return None, "no pose for %s on the pose stream" % self.jaw
        fruit = {n: q for n, q in self.poses.matching(self.fruit_prefix).items()
                 if not (n.endswith("_visual") or n.endswith("_collision"))}
        if not fruit:
            return None, "no %s* bodies on the pose stream" % self.fruit_prefix
        name = min(fruit, key=lambda n: math.dist(fruit[n], jaw))
        d = math.dist(fruit[name], jaw)
        if d > self.nearest_max:
            return None, ("nearest fruit %s is %.4f m from %s > attach_nearest_max_m %.4f"
                          % (name, d, self.jaw, self.nearest_max))
        return name, ("nearest fruit %s at %.4f m <= attach_nearest_max_m %.4f"
                      % (name, d, self.nearest_max))

    def _attach(self, name):
        if self.holding == name:
            return True, "already holding %s" % name
        if self.holding:
            return False, ("already holding %s -- release it before attaching "
                           "%s; this node holds one fruit at a time"
                           % (self.holding, name))
        before = self._offset(name)
        if before is None:
            return False, ("no pose for %s or %s on the pose stream, so the "
                           "weld could not be verified and was not sent"
                           % (name, self.jaw))
        self._track_start(name)
        self.last_attempt = name
        if self.confirm_attach:
            acked, ack = self._attach_confirmed(name)
            if not acked:
                self._undo_attach(name)
                return False, ("attach to %s NOT confirmed by the weld plugin "
                               "(D-102): %s" % (name, ack))
        else:
            gz_services.attach(grip_topics(name)["attach"])
        # VERIFY BY DRIFT. An attach that did not land leaves the fruit free,
        # and a free fruit in the jaws keeps moving relative to them.
        # SLEEP, do not spin. This runs inside a service callback; calling
        # rclpy.spin_once on a node the executor is already spinning re-enters
        # it. The pose cache is fed by another thread of the MultiThreadedExecutor
        # in main(), on a ReentrantCallbackGroup, so plain sleeping here still
        # sees fresh poses. With a single-threaded executor this loop would
        # observe a frozen cache and pass every time -- i.e. it would report
        # every weld as confirmed. That is why main() sets the executor
        # explicitly rather than calling rclpy.spin.
        end = self.get_clock().now().nanoseconds + self.timeout * 1e9
        samples, n_ok = [], 0
        t_att = self.get_clock().now().nanoseconds * 1e-9
        while self.get_clock().now().nanoseconds < end:
            time.sleep(0.05)
            now = self._offset(name)
            if now is None:
                continue
            n_ok += 1
            samples.append((self.get_clock().now().nanoseconds * 1e-9 - t_att,
                            math.dist(now, before)))
        if self.persist_s > 0.0:
            worst, raw, t_raw, _ = sustained_drift(samples, self.persist_s)
        else:
            raw = max((d for _, d in samples), default=0.0)
            worst, t_raw = raw, None
        n_raw_over = sum(1 for _, d in samples if d > self.tol)
        self.get_logger().info(
            "grasp_attach: %s drift held >= %.2f s %.4f m; raw max %.4f m at +%s s; "
            "%d of %d pairs > tol %.4f m"
            % (name, self.persist_s, worst, raw,
               "%.2f" % t_raw if t_raw is not None else "-", n_raw_over, n_ok, self.tol))
        # NO SAMPLES IS NOT A PASS. An earlier cut treated "never got a
        # co-stamped pair" as zero drift, which confirms every weld including
        # the ones that never formed.
        if n_ok < 5:
            self._undo_attach(name)
            return False, ("attach to %s NOT confirmed: only %d co-stamped "
                           "jaw/fruit pairs in %.1f s (skew limit %.3f s, %d "
                           "pairs rejected), so the weld was never observed"
                           % (name, n_ok, self.timeout, self.max_skew_s,
                              self._skipped))
        if worst > self.tol:
            # D-80 (revised): only a fruit that has clearly LEFT the jaw is
            # unwelded. A few mm of drift is the fruit settling between the
            # pads while the joint forms, and such a weld carries the fruit
            # (MEASURED GUI run 1: 7.3 mm, held to the bucket); undoing it put
            # the carry on friction, which dropped the fruit 0.25 m into the
            # transfer (GUI run 3). The release below clears it either way.
            if worst > self.undo_drift_m:
                self._undo_attach(name)
            else:
                with self._lock:
                    self.holding = name
                    self.ref = self._offset(name) or before
                    self.drift = 0.0
                    self.peak = 0.0
                return True, ("welded %s to %s with settling drift %.4f m > tol %.4f m "
                              "but <= undo_drift_m %.3f m: kept (D-80)"
                              % (name, self.jaw, worst, self.tol, self.undo_drift_m))
            return False, ("attach to %s NOT confirmed: jaw->fruit offset moved "
                           "%.4f m > tol %.4f m over %.1f s, so the weld did "
                           "not take" % (name, worst, self.tol, self.timeout))
        with self._lock:
            self.holding = name
            self.ref = before
            self.drift = 0.0
            self.peak = 0.0
        return True, ("welded %s to %s: offset (%.4f, %.4f, %.4f) m, drift "
                      "%.5f m <= tol %.4f m over %.1f s from %d co-stamped "
                      "pairs" % (name, self.jaw, before[0], before[1],
                                 before[2], worst, self.tol, self.timeout,
                                 n_ok))

    def _attach_confirmed(self, name):
        """D-102: attach `name` and CONFIRM the weld from the plugin state.

        D-101: 9 of 68 blind attaches never produced a weld (the plugin never
        reported `attached`) and 3 of the 4 carry losses were those. The
        drift check could not see all of them: a fruit gripped rigidly with no
        weld has zero drift (pilot5 fruit_02). The handshake reuses the
        track's watch, opened before the first request. Every request is
        gated on the fruit still being in the jaw (attach_nearest_max_m),
        because an attach welds at the CURRENT offset -- a late retry would
        weld a fallen fruit to the jaw. Returns (confirmed, short detail)."""
        topics = grip_topics(name)
        with self._lock:
            tr = self._track
        watch = (tr["watch"] if tr is not None and tr["name"] == name
                 and tr.get("watch") is not None else None)

        def gate():
            f, j = self.poses.position(name), self.poses.position(self.jaw)
            if f is None or j is None:
                return "no pose for %s or %s" % (name, self.jaw)
            dist = math.dist(f, j)
            if dist > self.nearest_max:
                return ("%s is %.4f m from %s > attach_nearest_max_m %.4f: not "
                        "in the jaw, an attach now would weld it where it lies"
                        % (name, dist, self.jaw, self.nearest_max))
            return None

        ok, detail = gz_services.attach_and_confirm(
            topics["attach"], topics["state"], timeout_s=self.sever_ack_s,
            repeats=self.sever_max, watch=watch, ready_timeout_s=self.sever_ready_s,
            retry_period_s=self.sever_retry_s, stopped=RT.stopped, gate=gate)
        try:
            m = json.loads(detail)
            short = "attach %s: %s after %d request(s), ack %.2f s wall (budget %.1f s)%s" % (
                name, m.get("outcome"), m.get("attach_requests", 0),
                m.get("ack_wall_s") or 0.0, self.sever_ack_s,
                "; gated: %s" % m["gate_reason"] if m.get("gate_reason") else "")
        except ValueError:
            short = "attach %s: %s" % (name, detail)
        if ok:
            self.get_logger().info("grasp_attach: ATTACH_CONFIRM (D-102) %s" % detail)
        else:
            self.get_logger().warn("grasp_attach: ATTACH_CONFIRM (D-102) NOT confirmed %s" % detail)
        return ok, short

    def _undo_attach(self, name):
        """D-80: an attach that was SENT but not confirmed may still form (the
        drift window can include the fruit settling before the joint takes),
        and nothing would ever release it: the caller is told nothing is held.
        MEASURED 2026-11-02 (GUI run): "attach ... NOT confirmed", then at the
        bucket "nothing held; release is a no-op", and the fruit stayed on the
        open jaw 1.6 mm from jaw_center. So undo it: detach is idempotent.
        D-102: through the confirmed sever (D-100), not the blind detach."""
        ok, sever = self._sever(name, label="UNDO_SEVER")
        self._track_end(name, "undone")
        self.get_logger().warn("grasp_attach: attach to %s not confirmed; %s so no "
                               "unconfirmed weld is left on the jaw (%s)"
                               % (name, "severed" if ok else "sever NOT confirmed", sever))

    def _release(self, name):
        if not name and getattr(self, "last_attempt", None):
            # D-80: a release with no fruit named (detector mode does not know
            # the simulator's name) still clears the last attach attempt.
            name = self.last_attempt
            self.last_attempt = None
            if not self.holding:
                ok, sever = self._sever(name)
                self._track_end(name, "released")
                return ok, ("nothing confirmed held; severed the last attach "
                            "attempt %s anyway: %s" % (name, sever))
        if not name:
            return True, "nothing held; release is a no-op"
        ok, sever = self._sever(name)
        if not ok and not RT.stopped():
            # D-102: D-101's one DETACH_ACK_TIMEOUT (8 requests, plugin still
            # `attached`) -- cause not identified. Retry ONCE on a FRESH state
            # watch (the handshake opens its own) before reporting failure.
            ok, again = self._sever(name, label="RELEASE_SEVER_RETRY", fresh=True)
            sever = "%s; retry on a fresh watch: %s" % (sever, again)
        self._track_end(name, "released")
        held = self.holding
        with self._lock:
            self.holding = None
            self.ref = None
        return ok, ("released %s (peak drift while held %.5f m, tol %.4f m); %s"
                    % (name, self.peak, self.tol, sever) if held == name
                    else "sent release for %s, which was not the held fruit "
                         "(%s); %s" % (name, held or "none", sever))

    def _sever(self, name, label="RELEASE_SEVER", fresh=False):
        """D-100 (a): sever `name`'s weld and CONFIRM it from the plugin state.

        D-99: the former blind `gz_services.detach` (three one-shot publishes)
        left the weld on after 10 of 54 releases; the plugin keeps one command
        slot, so a lost publish is simply lost. This is the startup handshake
        (gz_services.sever_and_confirm). The track's open watch on this fruit
        is reused when there is one (its buffer is cumulative, so the track's
        own drains do not consume what this reads); otherwise the handshake
        opens and closes its own. Returns (confirmed, detail)."""
        topics = grip_topics(name)
        with self._lock:
            tr = self._track
        watch = (tr["watch"] if not fresh and tr is not None and tr["name"] == name
                 and tr.get("watch") is not None else None)
        ok, detail = gz_services.sever_and_confirm(
            topics["detach"], topics["state"], timeout_s=self.sever_ack_s,
            repeats=self.sever_max, watch=watch, ready_timeout_s=self.sever_ready_s,
            retry_period_s=self.sever_retry_s, stopped=RT.stopped)
        try:
            m = json.loads(detail)
            short = "sever %s: %s after %d request(s), ack %.2f s wall (budget %.1f s)" % (
                name, m.get("outcome"), m.get("detach_requests", 0),
                m.get("ack_wall_s") or 0.0, self.sever_ack_s)
        except ValueError:
            short = "sever %s: %s" % (name, detail)
        if ok:
            self.get_logger().info("grasp_attach: %s (D-100) %s" % (label, detail))
        else:
            self.get_logger().warn("grasp_attach: %s (D-100) NOT confirmed %s" % (label, detail))
        return ok, short

    # ------------------------------------------------------------------- track
    def _track_start(self, name):
        """D-98: record `name` from the attach until track_after_release_s
        after its release: jaw and fruit positions with their stamps, and the
        weld plugin's OWN state (attached / detached) from the fruit's grip
        state topic, so a carry loss can be told apart as the fruit leaving
        the jaw, the pose being misread, or the joint not existing. The state
        watch is opened BEFORE the attach is sent (StateWatch's contract)."""
        with self._lock:
            old, self._track = self._track, None
        if old is not None and old.get("watch") is not None:
            old["watch"].close()
        watch = None
        if self.track_weld_state:
            try:
                watch = gz_services.watch_state(grip_topics(name)["state"])
            except Exception as exc:                      # noqa: BLE001
                self.get_logger().warn("grasp_attach: no weld state watch for %s (%s); the "
                                       "track records poses only" % (name, exc))
        with self._lock:
            self._track = dict(name=name, phase="attach", until=None, watch=watch)

    def _track_end(self, name, phase):
        with self._lock:
            if self._track is not None and self._track["name"] == name:
                self._track["phase"] = phase
                self._track["until"] = self._now() + self.track_after

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _track_tick(self, held, ref):
        with self._lock:
            tr = self._track
        if tr is None:
            return
        name, t = tr["name"], self._now()
        if held == name and tr["phase"] == "attach":
            tr["phase"] = "held"
        f, j = self.poses.position(name), self.poses.position(self.jaw)
        tf_, tj = self.poses.stamp(name), self.poses.stamp(self.jaw)
        weld = latest_state(tr["watch"].drain()) if tr.get("watch") is not None else None
        rec = dict(t=t, fruit=name, phase=tr["phase"], holding=held or "",
                   weld=weld, jaw=list(j) if j is not None else None,
                   fruit_xyz=list(f) if f is not None else None,
                   skew_s=None if tf_ is None or tj is None else tf_ - tj,
                   jaw_to_fruit_m=None if f is None or j is None else math.dist(f, j),
                   drift_m=None)
        if held == name and ref is not None and f is not None and j is not None:
            rec["drift_m"] = math.dist((f[0] - j[0], f[1] - j[1], f[2] - j[2]), ref)
        self.pub_track.publish(String(data=json.dumps(rec, default=float)))
        if tr["until"] is not None and t >= tr["until"]:
            with self._lock:
                if self._track is tr:
                    self._track = None
            if tr.get("watch") is not None:
                tr["watch"].close()

    # -------------------------------------------------------------------- tick
    def _tick(self):
        with self._lock:
            held, ref = self.holding, self.ref
        if held and ref is not None:
            now = self._offset(held)
            if now is not None:
                self.drift = math.dist(now, ref)
                self.peak = max(self.peak, self.drift)
        else:
            self.drift = 0.0
        self.pub_drift.publish(Float64(data=float(self.drift)))
        self.pub_state.publish(String(
            data="holding=%s drift_m=%.5f peak_m=%.5f tol_m=%.4f enabled=%s"
                 % (held or "none", self.drift, self.peak, self.tol,
                    self.enabled)))
        self._publish_marker(held)
        self._track_tick(held, ref)

    def _publish_marker(self, held):
        """Mark the held fruit AT ITS GAZEBO POSE.

        The pose comes from the same LinkPoseCache the rest of the stack reads,
        i.e. straight off the bridged simulator pose stream. Nothing here
        computes where the fruit "should" be from the weld, so RViz cannot show
        a fruit the simulator does not have -- which is the whole point of not
        driving the visual from the grasp state.
        """
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id = "world"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "grasp"
        m.id = 0
        m.type = Marker.SPHERE
        if not held:
            m.action = Marker.DELETE
            ma.markers.append(m)
            self.pub_mk.publish(ma)
            return
        pos = self.poses.position(held)
        if pos is None:
            return
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (
            float(pos[0]), float(pos[1]), float(pos[2]))
        m.pose.orientation.w = 1.0
        m.scale = Vector3(x=0.055, y=0.055, z=0.055)
        # green while the weld holds, red once it has drifted past tolerance
        bad = self.drift > self.tol
        m.color.r = 0.9 if bad else 0.1
        m.color.g = 0.1 if bad else 0.9
        m.color.b = 0.1
        m.color.a = 0.45
        ma.markers.append(m)
        self.pub_mk.publish(ma)


def main():
    RT.init()
    n = GraspAttachNode()
    # MULTITHREADED ON PURPOSE -- see _attach. The verification loop blocks
    # inside a service callback while the pose subscription must keep running,
    # and a single-threaded executor would starve it and confirm every weld.
    ex = MultiThreadedExecutor()
    ex.add_node(n)
    try:
        RT.spin_executor(ex)
    finally:
        # D-98: an open weld-state watch is an `ign topic -e` process group;
        # left running it survives the node (this container never reaps)
        tr = n._track
        if tr is not None and tr.get("watch") is not None:
            tr["watch"].close()
        ex.shutdown()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
