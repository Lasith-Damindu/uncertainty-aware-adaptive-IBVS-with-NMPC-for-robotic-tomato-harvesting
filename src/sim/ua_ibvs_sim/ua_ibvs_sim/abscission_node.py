#!/usr/bin/env python3
"""The pedicel monitor: severs a fruit's stem when it is pulled hard enough.

    ros2 run ua_ibvs_sim abscission_node

READ THIS BEFORE TRUSTING ANY DETACHMENT NUMBER
===============================================
THIS NODE DOES MUCH LESS THAN ITS ROS 1 NAMESAKE DID, AND THAT IS THE POINT.
The Classic version had to BE the pedicel, because (its own header)

    "Gazebo Classic has no breakable joint, and no detachable-joint plugin is
     installed on this machine [...] the pedicel that holds it to the truss is
     a spring-damper implemented HERE and applied through
     libgazebo_ros_force.so: F = -k*(p_fruit - p_anchor) - c*v_fruit"

It therefore integrated a spring in Python at 50 Hz, and carried a limitation
it could not escape: "It applies force to the fruit but NOT the equal and
opposite reaction to the truss, so pulling a fruit does not bend its own
truss."

Under Fortress both halves of that are obsolete (ROS2_PORT.md M-30):

  * THE SPRING IS DART'S. Each fruit hangs from a real DetachableJoint on a
    scaffold whose truss and pedicel joints carry real <spring_stiffness>.
    MEASURED and recorded in the development notes: DART honours spring_stiffness where
    Classic ignored it -- 2.0 N deflects the fruit 1.250 mm against a 1.225 mm
    prediction from F*L^2/k, returning to 0.000000 m on release. The reaction
    on the truss is now carried too, so pulling a fruit bends the truss it
    hangs from.
  * THE BREAK IS THE SIMULATOR'S. `ignition-gazebo6-detachable-joint-system`
    is installed; severing is one message on the fruit's own detach topic.

So all that is left for this node is the DECISION: watch how far each fruit has
been pulled from where it hangs, convert that to pedicel tension, and sever
when the tension exceeds this fruit's ripeness-dependent detachment threshold.

WHAT IS AND IS NOT PHYSICAL
---------------------------
  * PHYSICAL -- the fruit's mass, inertia, gravity, its contact with the jaws
    and the scaffold, the compliance it shows when pulled, the reaction that
    compliance puts back into the truss, and the fact that the arm must do real
    work against it. All of that is DART's, integrated at the physics rate.
  * NOT PHYSICAL -- the THRESHOLD TEST. Tension is estimated here from measured
    stretch times a declared stiffness, sampled at the pose-stream rate, not
    read out of the constraint solver. Fortress 6 exposes no joint-force
    feedback for a DetachableJoint, so this is the best available estimate and
    it is an estimate. It is reported with the measured stretch alongside it in
    every event so the two can be checked against each other.

THE THRESHOLD is the TOTAL pedicel tension (elastic + damping), because that is
what a real pedicel carries. Because a damping term can spike on a fast jerk, a
break additionally requires the threshold to be exceeded for `detach_hold_ticks`
consecutive updates -- so a transient as the jaws close does not count as a
pick.

VELOCITY IS DIFFERENTIATED, NOT MEASURED. Classic's ModelStates carried a
twist; Fortress's Pose_V does not (link_poses.LinkPoseCache, point 1). When no
velocity estimate is available the damping term is DROPPED and the event says
so, rather than substituting a zero -- a fabricated zero would silently turn
the test into a pure-stiffness one and detach on stretch alone.

DETACHMENT IS TREATED AS ONE-WAY HERE, THOUGH THE SIMULATOR ALLOWS OTHERWISE.
VERIFIED against the installed plugin: gz-sim 6.18 does advertise an `attach`
topic beside `detach`. It is not used, because re-attaching restores the JOINT
and not the fruit's STATE -- the body keeps whatever pose and velocity it had
when it landed, and the joint is recreated wherever the two links then are.
A scene reset therefore respawns the crop; see the fruit model's template.

VERIFICATION IS BY DISPLACEMENT, not by the plugin's `/state` topic, and that
is a trade rather than an oversight. `/state` is the simulator's own report and
would be the stronger signal, but it is a gz-transport topic that would need a
bridge entry per fruit; watching the fruit actually leave its rest pose needs
no new plumbing and catches one failure `/state` would not -- a joint that was
severed while something else still holds the fruit.
"""
import math
import os

import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from ua_ibvs_sim import gz_services
from ua_ibvs_sim.link_poses import LinkPoseCache

#: Detachment force by USDA ripeness stage, newtons. Ripe fruit abscise more
#: easily -- that is the whole basis of selective harvesting, and it is why the
#: threshold is per-fruit rather than a single constant.
#: source: tomato_plantation_description/config/tomato_biophysics.yaml, whose
#: own `source:` fields carry the citations. Overridden per anchor when the
#: anchor table names a detach_force_N.
DETACH_N_BY_RIPENESS = {
    "green": 18.0,
    "breaker": 15.0,
    "turning": 13.0,
    "pink": 11.0,
    "light_red": 10.0,
    "red": 9.0,
}


class Pedicel:
    """One fruit's attachment state."""

    __slots__ = ("name", "anchor", "threshold_n", "attached", "over_ticks",
                 "peak_force_n", "force_n", "stretch_m", "rest_xyz",
                 "detach_time", "damped")

    def __init__(self, name, anchor, threshold_n):
        self.name = name
        self.anchor = anchor
        self.threshold_n = threshold_n
        self.attached = True
        self.over_ticks = 0
        self.peak_force_n = 0.0
        self.force_n = 0.0
        self.stretch_m = 0.0
        self.rest_xyz = None        # where it hangs, learned on first sight
        self.detach_time = None
        self.damped = False         # was a velocity estimate available?


class AbscissionNode(Node):

    def __init__(self):
        super().__init__("abscission_node")
        pkg = get_package_share_directory("ua_ibvs_sim")

        self.declare_parameter("world", "ibvs_bench")
        self.declare_parameter("config", os.path.join(
            pkg, "config", "single_plant.yaml"))
        self.declare_parameter("anchors", os.path.join(
            pkg, "config", "fruit_anchors.yaml"))
        self.declare_parameter("name_prefix", "fruit_")
        self.declare_parameter("enabled", True)
        self.declare_parameter("rate", 50.0)
        # Pedicel stiffness and damping. These are NOT applied as a force any
        # more -- DART carries the real compliance. They are the coefficients
        # that convert MEASURED stretch and rate into the tension the
        # threshold is compared against, so they must stay equal to the
        # scaffold's own joint stiffness or the estimate is of a different
        # spring from the one the arm is pulling on.
        self.declare_parameter("stiffness", 0.0)   # 0 = take from config
        self.declare_parameter("damping", 0.0)
        self.declare_parameter("detach_hold_ticks", 3)
        # A fruit has to settle before its resting position means anything.
        # Sampling a rest pose while the crop is still dropping onto its
        # pedicels registers a large bogus stretch and detaches the whole field
        # on the first tick -- measured under Classic as "the crop detaches
        # itself at t=0", which is what preload_audit_after_s guarded there.
        self.declare_parameter("settle_s", 8.0)
        self.declare_parameter("verify_s", 5.0)
        #: Maximum distance a fruit must move from its rest pose to confirm
        #: detachment, in metres. A fruit need not move metres to prove it is
        #: free -- once the pedicel is severed the fruit either falls under
        #: gravity or leaves with the gripper. 0.05 m (5 cm) is far beyond any
        #: pedicel stretch and reliably separates a severed fruit from one that
        #: is still attached but oscillating.
        self.declare_parameter("verify_distance_m", 0.05)
        #: WHICH TEST DECIDES DETACHMENT. D-43 step (b).
        #:
        #:   moment          M = k_knuckle * |theta| >= Mb, with theta the
        #:                   RESULTANT of the knuckle's x/y pair read straight
        #:                   off the simulator. Physical, and the default.
        #:   legacy_stretch  F = gain * |displacement| >= detach_force_N. Kept
        #:                   ONLY so the old behaviour can be reproduced for
        #:                   comparison. It is not a physical measurement and it
        #:                   drops the crop: MEASURED 2026-09-09, 15 of 16 fruit
        #:                   detached under their own weight between sim t 8.2
        #:                   and 20.6 s with no arm motion at all.
        self.declare_parameter("criterion", "moment")
        self.declare_parameter("joint_states_topic", "/plant/joint_states")
        #: How long to wait for the joint angles before saying so. Sim seconds.
        self.declare_parameter("joint_timeout_s", 30.0)

        def p(n):
            return self.get_parameter(n).value

        self.world = p("world")
        self.prefix = p("name_prefix")
        self.enabled = bool(p("enabled"))
        self.hold_ticks = int(p("detach_hold_ticks"))
        self.settle_s = float(p("settle_s"))
        self.verify_s = float(p("verify_s"))
        self.verify_distance_m = float(p("verify_distance_m"))

        with open(p("anchors")) as fh:
            self.anchors = {a["name"]: a
                            for a in yaml.safe_load(fh)["fruit_anchors"]}
        with open(p("config")) as fh:
            cfg = yaml.safe_load(fh)["single_plant"]
        ab = cfg.get("abscission", {})
        # THE PROXY GAIN, NOT THE PEDICEL STIFFNESS. See single_plant.yaml.
        # `stiffness_n_per_m` was removed there because it was a second,
        # independently maintained declaration of a physical fact the SDF
        # already derives, and it was wrong by 41x. What remains is the gain the
        # linear-stretch proxy needs to keep firing at the thresholds this scene
        # was built around; the true stiffness is read alongside it purely so
        # every run states the discrepancy rather than hiding it.
        self.criterion = str(p("criterion")).strip().lower()
        if self.criterion not in ("moment", "legacy_stretch"):
            raise RuntimeError(
                "criterion:=%r is neither 'moment' nor 'legacy_stretch'. "
                "Refusing to guess which physics decides detachment."
                % self.criterion)
        self.k = float(p("stiffness")) or float(
            ab.get("legacy_stretch_gain_n_per_m",
                   ab.get("stiffness_n_per_m", 300.0)))
        self._k_true = self._derived_stiffness()
        self.c = float(p("damping")) or float(ab.get("damping_n_s_per_m", 5.0))

        # ONLY WARN WHEN THE PROXY IS ACTUALLY IN USE. Under criterion:=moment
        # the gain is not read at all, and leaving the warning unconditional
        # made every healthy run print "no detachment force from this node is a
        # physical measurement" when the opposite had just become true.
        if (self.criterion == "legacy_stretch" and self._k_true is not None
                and abs(self.k - self._k_true) > 0.1 * self._k_true):
            self.get_logger().warn(
                "pedicel model: using the LEGACY STRETCH PROXY gain %.1f N/m, "
                "but the derived stiffness is %.2f N/m (ratio %.1fx). Detach "
                "thresholds are reached at a stretch the real spring would not "
                "produce, and this configuration DROPS THE CROP -- measured, 15 "
                "of 16 fruit detach under their own weight within 21 s of sim "
                "time. Use the default criterion:=moment. See D-43 step (b)."
                % (self.k, self._k_true, self.k / self._k_true))
        self.k_kn, self.Mb = self._knuckle_mechanics()
        self._theta = {}            # anchor id -> (theta_x, theta_y)
        self._joint_t0 = None       # sim time the first joint state arrived
        self._joint_warned = False
        self._joint_timeout = float(p("joint_timeout_s"))
        if self.criterion == "moment":
            if self.k_kn is None or self.Mb is None:
                raise RuntimeError(
                    "criterion:=moment needs k_knuckle_Nm_per_rad and "
                    "detach_bending_moment_Nm in the anchor table's `meta`, and "
                    "%s has neither. Regenerate it with "
                    "scripts/derive_pedicel_meta.py." % p("anchors"))
            self.create_subscription(JointState, p("joint_states_topic"),
                                     self._on_joints, 20)
            self.get_logger().info(
                "abscission criterion: MOMENT. M = %.6f Nm/rad * |theta| >= "
                "%.6f Nm  (theta at %.4f rad). Angles from %s; the stretch "
                "proxy is not used." % (self.k_kn, self.Mb, self.Mb / self.k_kn,
                                        p("joint_states_topic")))
        else:
            self.get_logger().error(
                "abscission criterion: LEGACY_STRETCH. This is not a physical "
                "measurement and it drops the crop -- MEASURED, 15 of 16 fruit "
                "detach under their own weight within 21 s of sim time. It "
                "exists to reproduce the old behaviour for comparison. See D-43.")
        self.poses = LinkPoseCache(self)
        self.pub_status = self.create_publisher(String, "~/status", 1)
        self.pub_events = self.create_publisher(String, "~/events", 10)
        self.pedicels = {}
        self._t0 = self.get_clock().now()
        self._pending = {}          # name -> sim time the detach was sent

        hz = float(p("rate"))
        self.create_timer(1.0 / hz, self._tick)
        self.create_timer(1.0, self._publish_status)
        if self.criterion == "moment":
            self.get_logger().info(
                "abscission: hold=%d ticks, settle=%.0f s (sim). The spring "
                "itself is DART's; this node only decides when to sever. The "
                "stretch gain and damping are NOT read on this criterion."
                % (self.hold_ticks, self.settle_s))
        else:
            self.get_logger().info(
                "abscission: k=%.1f N/m c=%.2f Ns/m, hold=%d ticks, settle=%.0f s "
                "(sim). The spring itself is DART's; this node only decides when "
                "to sever." % (self.k, self.c, self.hold_ticks, self.settle_s))

    # ------------------------------------------------------------- threshold
    def _threshold_for(self, name):
        """Detachment force for this fruit, newtons.

        Anchor table first -- it carries the per-fruit value the plantation
        generator derived -- then the ripeness table, and a fruit whose
        ripeness is unknown gets the GREEN (hardest) threshold rather than a
        mean. Erring toward "hard to pick" makes an unlabelled fruit fail
        loudly instead of falling off at a touch.
        """
        a = self.anchors.get(self._anchor_name(name))
        if a is None:
            return DETACH_N_BY_RIPENESS["green"]
        if a.get("detach_force_N") is not None:
            return float(a["detach_force_N"])
        ripe = a.get("ripeness")
        if ripe not in DETACH_N_BY_RIPENESS:
            self.get_logger().warn(
                "fruit %s has ripeness %r, not one of %s; using the GREEN "
                "threshold %.1f N so it cannot be picked by accident"
                % (name, ripe, sorted(DETACH_N_BY_RIPENESS),
                   DETACH_N_BY_RIPENESS["green"]))
            return DETACH_N_BY_RIPENESS["green"]
        return DETACH_N_BY_RIPENESS[ripe]

    def _knuckle_mechanics(self):
        """(k_knuckle Nm/rad, detach moment Nm) from the anchor table's `meta`.

        ONE SOURCE. `meta` is written by scripts/derive_pedicel_meta.py from
        tomato_biophysics.yaml, the same inputs the SDF joint springs come from
        (D-43). Nothing here restates either number.
        """
        try:
            with open(self.get_parameter("anchors").value) as fh:
                meta = yaml.safe_load(fh).get("meta") or {}
        except Exception:                                    # noqa: BLE001
            return None, None
        k = meta.get("k_knuckle_Nm_per_rad")
        m = meta.get("detach_bending_moment_Nm")
        return (float(k) if k else None), (float(m) if m else None)

    def _on_joints(self, msg):
        """Cache the abscission joint angles by anchor id.

        The scaffold publishes ONLY these 32 joints (make_single_plant.py
        restricts the publisher), so this is a small message and no filtering
        beyond the name suffix is needed.
        """
        if self._joint_t0 is None:
            self._joint_t0 = (self.get_clock().now() - self._t0).nanoseconds * 1e-9
            self.get_logger().info(
                "abscission: first joint state after %.1f s (sim), %d joints"
                % (self._joint_t0, len(msg.name)))
        for n, q in zip(msg.name, msg.position):
            if n.endswith("_abscission_x"):
                fid = n[:-len("_abscission_x")]
                tx, ty = self._theta.get(fid, (0.0, 0.0))
                self._theta[fid] = (float(q), ty)
            elif n.endswith("_abscission_y"):
                fid = n[:-len("_abscission_y")]
                tx, ty = self._theta.get(fid, (0.0, 0.0))
                self._theta[fid] = (tx, float(q))

    def _knuckle_moment(self, p):
        """(moment Nm, theta rad) at this fruit's knuckle, or (None, None).

        THE RESULTANT, NOT EITHER AXIS. `abscission_x` and `abscission_y` are
        the two halves of one 2-DOF knuckle, so the bending they carry is the
        magnitude of the pair -- the generator's own annotation says so. Testing
        them separately would under-report a fruit pushed on the diagonal by
        up to sqrt(2).
        """
        a = self.anchors.get(p.name)
        if a is None:
            return None, None
        th = self._theta.get(a["id"])
        if th is None:
            return None, None
        theta = math.hypot(th[0], th[1])
        return self.k_kn * theta, theta

    def _derived_stiffness(self):
        """Mean derived series stiffness from the anchor table's `meta`, or None.

        ONE SOURCE. Written by scripts/derive_pedicel_meta.py from
        tomato_biophysics.yaml, the same inputs the SDF joint springs come from.
        Absent on an anchor table generated before D-43, in which case this
        returns None and the discrepancy warning is simply not emitted.
        """
        try:
            with open(self.get_parameter("anchors").value) as fh:
                meta = (yaml.safe_load(fh) or {}).get("meta") or {}
            v = meta.get("k_series_N_per_m_mean")
            return float(v) if v else None
        except Exception:
            return None

    def _anchor_name(self, fruit_name):
        """fruit_03 -> the anchor table key the field spawned it from.

        fruit_field spawns in anchor order, so the index maps straight through.
        Kept as one function so the coupling is in a single place: if the
        spawner's naming ever changes, this is what has to change with it.
        """
        try:
            i = int(fruit_name[len(self.prefix):])
        except (ValueError, IndexError):
            return None
        keys = sorted(self.anchors)
        return keys[i] if 0 <= i < len(keys) else None

    # ------------------------------------------------------------------ tick
    def _adopt(self, name):
        p = Pedicel(name, self._anchor_name(name), self._threshold_for(name))
        self.pedicels[name] = p
        self.get_logger().info(
            "adopted %s: detachment threshold %.1f N" % (name, p.threshold_n))
        return p

    def _tick(self):
        if not self.enabled:
            return
        elapsed = (self.get_clock().now() - self._t0).nanoseconds * 1e-9
        seen = self.poses.matching(self.prefix)

        for name, xyz in sorted(seen.items()):
            p = self.pedicels.get(name) or self._adopt(name)
            if not p.attached:
                self._verify_detached(p, xyz, elapsed)
                continue

            pos = np.asarray(xyz, float)
            # Rest pose is learned, not read from the anchor table, because the
            # fruit settles a little onto its pedicel under its own weight
            # after the spawn. Comparing against the SPAWN point would report
            # that settling as permanent stretch and bias every threshold test
            # by the same offset.
            if p.rest_xyz is None:
                if elapsed < self.settle_s:
                    continue
                p.rest_xyz = pos
                self.get_logger().info(
                    "%s rest pose learned at (%.4f, %.4f, %.4f) after %.1f s"
                    % (name, pos[0], pos[1], pos[2], elapsed))
                continue

            if self.criterion == "moment":
                self._tick_moment(p, elapsed)
                continue

            d = pos - p.rest_xyz
            stretch = float(np.linalg.norm(d))
            force = self.k * stretch
            v, dt = self.poses.velocity(name)
            p.damped = v is not None
            if p.damped and stretch > 1e-9:
                # Damping opposes the RATE OF STRETCH, i.e. the component of
                # velocity along the stretch direction -- not |v|. Using the
                # speed would have a fruit swinging sideways on its pedicel
                # register a large damping tension while the stem is not being
                # extended at all.
                rate = float(np.dot(np.asarray(v, float), d / stretch))
                force += self.c * max(0.0, rate)

            p.stretch_m = stretch
            p.force_n = force
            p.peak_force_n = max(p.peak_force_n, force)

            if force >= p.threshold_n:
                p.over_ticks += 1
                if p.over_ticks >= self.hold_ticks:
                    self._detach(p, elapsed)
            else:
                p.over_ticks = 0

    def _tick_moment(self, p, elapsed):
        """Detach on the knuckle's own bending moment. D-43 step (b).

        NO REST OFFSET IS SUBTRACTED, and that is deliberate. The knuckle's
        spring zero IS the joint origin, so the angle the simulator reports is
        the angle the spring is actually bent through, and the moment it carries
        under gravity is a real moment a real pedicel also carries. Learning a
        rest angle and subtracting it -- which the stretch route has to do --
        would discard exactly the preload that decides how much more the arm has
        to add.
        """
        m, theta = self._knuckle_moment(p)
        if m is None:
            if (self._joint_t0 is None and not self._joint_warned
                    and elapsed > self._joint_timeout):
                self._joint_warned = True
                self.get_logger().error(
                    "no abscission joint angles after %.0f s (sim) on %r, so "
                    "NOTHING WILL EVER DETACH. The scaffold must carry the "
                    "restricted JointStatePublisher that make_single_plant.py "
                    "emits, and config/gz_bridge.yaml must bridge "
                    "/world/<w>/model/single_plant/joint_state. Refusing to "
                    "fall back to the stretch proxy: it drops the crop."
                    % (self._joint_timeout,
                       self.get_parameter("joint_states_topic").value))
            return
        p.stretch_m = theta               # reported as the measured quantity
        p.force_n = m
        p.peak_force_n = max(p.peak_force_n, m)
        if m >= self.Mb:
            p.over_ticks += 1
            if p.over_ticks >= self.hold_ticks:
                self._detach(p, elapsed)
        else:
            p.over_ticks = 0

    def _detach(self, p, elapsed):
        topic = "/fruit/%s/detach" % p.name
        ok, detail = gz_services.detach(topic)
        p.attached = False
        p.detach_time = elapsed
        self._pending[p.name] = elapsed
        # EVERY MESSAGE PRINTS THE MEASURED VALUE AND THE THRESHOLD IT WAS
        # COMPARED AGAINST -- the workspace logging convention. A bare
        # "detached" would make a threshold bug invisible.
        if self.criterion == "moment":
            # MEASURED value and THRESHOLD, both, per the workspace convention.
            msg = ("detach|%s|M=%.5fNm >= Mb=%.5fNm|theta=%.4frad "
                   "(limit %.4f)|k_knuckle=%.6f|peak=%.5fNm|t=%.1fs"
                   % (p.name, p.force_n, self.Mb, p.stretch_m,
                      self.Mb / self.k_kn, self.k_kn, p.peak_force_n, elapsed))
        else:
            msg = ("detach|%s|F=%.2fN >= thr=%.2fN|stretch=%.4fm|k=%.1f|"
                   "damping=%s|peak=%.2fN|t=%.1fs"
                   % (p.name, p.force_n, p.threshold_n, p.stretch_m, self.k,
                      "on" if p.damped else "OFF(no velocity estimate)",
                      p.peak_force_n, elapsed))
        self.pub_events.publish(String(data=msg))
        if ok:
            self.get_logger().info("abscission: %s" % msg)
        else:
            self.get_logger().error(
                "abscission: %s -- but the detach publish FAILED: %s. The "
                "fruit is still attached; the pick will present as a large "
                "placement error, not as an attachment failure." % (msg, detail))

    def _verify_detached(self, p, xyz, elapsed):
        """Confirm the sever actually took, and retry once if it did not.

        A lost `ign topic -p` publish is a MEASURED failure mode on this
        machine (gz_services.clear_wrench), and detaching is idempotent, so the
        cheap fix is to look and re-send. The test is displacement from the
        rest pose: a severed fruit either falls under gravity or leaves with
        the gripper, and either way it moves far more than the pedicel's own
        travel. The verify_distance_m parameter (default 0.05 m) is a fixed,
        physically-meaningful threshold -- it does not scale with the stretch
        at detach and therefore does not inherit the stretch proxy's errors.
        """
        sent = self._pending.get(p.name)
        if sent is None or elapsed - sent < self.verify_s:
            return
        moved = (float(np.linalg.norm(np.asarray(xyz, float) - p.rest_xyz))
                 if p.rest_xyz is not None else 0.0)
        # Fixed distance threshold (default 5 cm). A fruit that is still
        # attached cannot move this far from its rest pose; the pedicel stretch
        # at detach is at most a few mm. This is a PHYSICAL threshold, not a
        # multiple of the estimated stretch.
        thresh = self.verify_distance_m
        del self._pending[p.name]
        if moved < thresh:
            self.get_logger().warn(
                "%s has moved only %.4f m (< %.4f m) %.1f s after its detach "
                "was sent -- the publish was probably dropped by gz-transport "
                "discovery. Re-sending (detach is idempotent)."
                % (p.name, moved, thresh, self.verify_s))
            ok, detail = gz_services.detach("/fruit/%s/detach" % p.name)
            if not ok:
                self.get_logger().error(
                    "re-send of %s detach FAILED: %s" % (p.name, detail))
            self._pending[p.name] = elapsed
        else:
            self.get_logger().info(
                "%s detach confirmed: moved %.4f m (> %.4f m) within %.1f s"
                % (p.name, moved, thresh, self.verify_s))

    def _publish_status(self):
        att = [n for n, p in self.pedicels.items() if p.attached]
        det = [n for n, p in self.pedicels.items() if not p.attached]
        self.pub_status.publish(String(data=(
            "attached=%d detached=%d | %s" % (
                len(att), len(det),
                ", ".join("%s F=%.1f/%.1fN s=%.1fmm" % (
                    n, self.pedicels[n].force_n,
                    self.pedicels[n].threshold_n,
                    1000.0 * self.pedicels[n].stretch_m)
                    for n in sorted(att)[:6])))))


def main(args=None):
    RT.init(args)
    node = AbscissionNode()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
