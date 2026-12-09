#!/usr/bin/env python3
"""Turn detections into VisualFeatures: s, Sigma_s, Z, sigma_Z and confidence.

THE PHASE 1 DELIVERABLE. This is the node that produces the single quantity the
whole UA-DIBVS-NMPC architecture is built around -- a per-feature covariance
Sigma_s that is MEASURED rather than assumed -- and publishes it on the frozen
ua_ibvs_msgs/VisualFeatures contract.

WHAT IT DOES NOT DO, ON PURPOSE
-------------------------------
It does not detect, and it does not control. It sits between the two:

    tomato_detector_node  --PotatoDetectionArray-->  THIS  --VisualFeatures-->  ua_ibvs_control

Reading the EXISTING detector's output rather than replacing it is deliberate.
The detector is shared across every arm of the ablation on purpose: if the arms
saw different perception, any difference in their behaviour could be blamed on
perception rather than on the control law, and the comparison would prove
nothing. It also means this node changes nothing that already works -- no
existing node was modified to add it.

WHERE THE FOUR CONFIDENCE COMPONENTS COME FROM
----------------------------------------------
See uncertainty.py for the definitions and their bases. In summary, MEASURED on
this workspace (DESIGN_DECISIONS.md D-12): the detector score is real on
hardware and a declared shape surrogate in sim; sigma_Z is real on both;
the temporal residual is free from the tracker's own innovation; and the
keypoint-heatmap term DOES NOT EXIST -- there is no keypoint model here -- so it
is published as NaN, meaning not measured, and the aggregate renormalises over
what is present instead of substituting a neutral value.

TWO RANGE BRANCHES
------------------
Stereo depth stops at the camera's floor (the Gemini 305's 0.04 m operating
minimum, gemini305.yaml) and wherever matching fails. The radius branch
Z = fx*R/r keeps working while the fruit is in the colour image. Both are
computed every frame, fused by inverse
variance, and their DISAGREEMENT is logged with both values -- it is the only
direct evidence available about fruit-size error.

TIME
----
Every published stamp is the ACQUISITION stamp of the detection frame, copied
through. Never the node's own clock. A controller that acts once per new frame
gates on this stamp, and a free-running clock would make every frame look new
-- which is exactly how this workspace once integrated stale data at 20 Hz
against a 6 Hz camera and drove the fruit off the frame.

CONFIG
------
No magic numbers in this file. Everything lives in config/uncertainty.yaml and
is re-read live every frame, so `ros2 param set /uncertainty_node <name> <v>`
retunes without a relaunch.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-06)
---------------------------------------------------
* `CameraInfo.K` is `CameraInfo.k` in ROS 2. Reading the wrong one is a silent
  AttributeError inside a callback, i.e. a node that runs and never publishes.
* rospy's `buff_size` does not exist in rclpy. The same failure it guarded
  against -- a backlogged queue handing this callback a STALE depth frame,
  which is not a slow frame but a WRONG one -- is prevented here with a
  depth-1 sensor-data QoS profile, which drops old samples instead of queuing
  them.
* `rospy.log*_throttle(period, ...)` becomes
  `self.get_logger().*(msg, throttle_duration_sec=period)`.
* Every tunable is declared as a ROS 2 parameter at startup; ROS 2 refuses to
  read an undeclared parameter, so the TUNE table below is now also the
  declaration list.
"""
import numpy as np
import rclpy
from visual_servo_core import cultivar
from visual_servo_core import depth_image as DEPTH
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from rclpy.time import Time
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64, Float64MultiArray, MultiArrayDimension

from potato_arm_msgs.msg import PotatoDetectionArray
from ua_ibvs_msgs.msg import ScheduledGain, VisualFeatures
from ua_ibvs_perception import depth_fuse as DF
from ua_ibvs_perception import track as T
from ua_ibvs_perception import uncertainty as U

_Z_SOURCE = {"UNKNOWN": VisualFeatures.Z_UNKNOWN,
             "STEREO": VisualFeatures.Z_STEREO,
             "RADIUS": VisualFeatures.Z_RADIUS,
             "FUSED": VisualFeatures.Z_FUSED}

# Depth-1 BEST_EFFORT: keep the newest sample, drop the rest. See the port note
# on buff_size above.
SENSOR_QOS = QoSProfile(depth=1,
                        reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)
# Matches a latched publisher, so a retained camera_info still arrives when
# this node starts after the detector. See the note where it is used.
LATCHED_QOS = QoSProfile(depth=1,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)


class UncertaintyNode(Node):
    # Name, default, cast. Data-driven so the startup log, the parameter
    # declarations and the live refresh cannot drift apart from each other.
    TUNE = (
        # the cultivar's d_eq/2 (readiness T1.6); this was a 0.020 literal
        ("fruit_radius_m", cultivar.fruit_radius_m(), float),
        ("fruit_radius_sigma_m", 0.004, float),
        ("radius_bias_px", 0.95, float),
        ("depth_disk_frac", 0.6, float),
        ("depth_min_px", 5, int),
        ("depth_mad_k", 3.0, float),
        ("depth_floor_m", DF.stereo_depth_floor_m(), float),
        ("depth_ceil_m", 2.0, float),
        ("sigma_z_ref_m", 0.010, float),
        ("detector_has_score", False, bool),
        ("surrogate_k", 2.0, float),
        # readiness T2.5: a non-finite detector confidence is MISSING (dropped
        # by aggregate) and that frame takes lambda_min. False = the former
        # substitution of 1.0, i.e. full confidence for a broken detection.
        ("nonfinite_conf_min_gain", True, bool),
        ("w_detector", 0.30, float),
        ("w_heatmap", 0.00, float),
        ("w_depth", 0.35, float),
        ("w_temporal", 0.35, float),
        ("kf_meas_px", 3.0, float),
        ("kf_meas_r_px", 2.0, float),
        ("kf_accel_px_s2", 400.0, float),
        ("kf_conf_floor", 0.05, float),
        ("miss_tolerance", 3, int),
        ("assignment", "greedy", str),
        ("d_max_px", 120.0, float),
        ("lambda_min", 0.10, float),
        ("lambda_max", 0.60, float),
        ("gain_mode", "linear", str),
        ("kappa", 0.02, float),
    )

    def __init__(self):
        super().__init__("uncertainty_node")

        for name, default, _cast in self.TUNE:
            self.declare_parameter(name, default)

        self.tune = {}
        self._refresh(first=True)

        self.K = None
        self.K_res = None
        self.depth = None
        self.depth_res = None
        self._banner_done = False
        self.tracker = T.Tracker()
        self._apply_tracker_cfg()

        self.last_stamp = None
        self.n_pub = 0
        self.n_frames = 0
        self.c_seen = []
        self.dt_seen = []
        self.warned_no_scipy = False

        self.pub = self.create_publisher(VisualFeatures, "~/features", 10)
        # The scheduled gain is published separately as well: it is the thing a
        # human watches while tuning, and rqt_plot cannot dig it out of a
        # custom message.
        self.pub_lambda = self.create_publisher(Float64, "~/lambda", 1)
        # readiness T3.4 (H3): the same gain STAMPED, per track, with the
        # innovation chi-square, so a servo can match it to its own frame.
        # ~/lambda above carries no stamp and no track, so it cannot be.
        self.pub_gain = self.create_publisher(ScheduledGain, "~/gain", 10)

        # THE TWO RANGE BRANCHES, SEPARATELY, for anything that needs to check
        # they agree. VisualFeatures carries only the FUSED z and sigma_z, by
        # design -- it is the controller contract and it was frozen after
        # Phase 1 -- so the disagreement that diagnoses a bad fx or a bad fruit
        # prior is currently visible ONLY in a throttled log line. That is not
        # something an acceptance test can assert on.
        #
        # This is a DIAGNOSTIC stream, not part of the contract: a plain
        # std_msgs type, so adding it changes no message anyone else depends
        # on. It is self-describing -- the layout labels below name every
        # field, in order, on the wire -- rather than an opaque array with the
        # meaning buried in a comment.
        #
        # Published ONLY when both branches are live and the sample is a real
        # measurement (not a coasted prediction), because a gap between a
        # measurement and a propagated guess measures the filter, not the
        # branches.
        self.pub_range = self.create_publisher(
            Float64MultiArray, "~/range_agreement", 10)

        # CAMERA_INFO IS LATCHED AT THE SOURCE, AND ONE SUBSCRIPTION IS NOT
        # ENOUGH. The detector publishes camera_info_used ONCE, with
        # TRANSIENT_LOCAL durability, when it decides where its intrinsics come
        # from. A VOLATILE subscriber that connects after that moment never
        # receives it -- ROS 2 delivers the retained sample only to a
        # subscriber that also asks for TRANSIENT_LOCAL. MEASURED: this node
        # started 40 s after the detector, self.K stayed None forever, and the
        # control loop returned at its first gate on every tick. Nothing in the
        # log said so, because "waiting for camera_info" is also what a healthy
        # startup looks like.
        #
        # But asking for TRANSIENT_LOCAL alone is not right either: a
        # TRANSIENT_LOCAL subscriber is INCOMPATIBLE with a VOLATILE publisher,
        # so pointing this at the bridge's raw /gemini305/color/camera_info would then
        # connect to nothing. Both are created: the volatile one carries live
        # updates from any publisher, the transient-local one retrieves the
        # retained sample from a latched one. _on_info only assigns K, so
        # receiving the same message twice is harmless.
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info, 1)
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info,
                                 LATCHED_QOS)
        self.create_subscription(Image, "~/depth", self._on_depth, SENSOR_QOS)
        self.create_subscription(PotatoDetectionArray, "~/detections",
                                 self._on_det, 1)

        self.get_logger().info(
            "uncertainty_node: %s -> %s"
            % (self.resolve_topic_name("~/detections"),
               self.resolve_topic_name("~/features")))
        self.create_timer(10.0, self._summary)

    # ---- configuration ---------------------------------------------------
    def _refresh(self, first=False):
        changed = []
        for name, _default, cast in self.TUNE:
            val = cast(self.get_parameter(name).value)
            if not first and val != self.tune.get(name):
                changed.append("%s %s -> %s" % (name, self.tune[name], val))
            self.tune[name] = val
        if first:
            self.get_logger().info(
                "uncertainty_node tuning: %s"
                % " ".join("%s=%s" % (n, self.tune[n]) for n, _, _ in self.TUNE))
        elif changed:
            self.get_logger().info(
                "uncertainty_node tuning changed: %s" % ", ".join(changed))
            self._apply_tracker_cfg()

    def _apply_tracker_cfg(self):
        self.tracker.configure(self.tune["kf_meas_px"],
                               self.tune["kf_meas_r_px"],
                               self.tune["kf_accel_px_s2"],
                               self.tune["miss_tolerance"],
                               c_min=self.tune["kf_conf_floor"],
                               assignment=self.tune["assignment"])

    # ---- subscriptions ---------------------------------------------------
    def _on_info(self, m):
        # ROS 2 spells this field `k`, not `K`.
        self.K = np.array(m.k, dtype=np.float64).reshape(3, 3)
        self.K_res = (int(m.width), int(m.height))

    def _on_depth(self, m):
        # 32FC1 metres or 16UC1 millimetres (the Orbbec driver), T4.4
        z, why = DEPTH.decode_msg(m)
        if z is None:
            self.get_logger().warn(
                "uncertainty_node: %s - the stereo branch is disabled" % why,
                throttle_duration_sec=10.0)
            return
        self.depth = z
        self.depth_res = (int(m.width), int(m.height))

    # ---- the work --------------------------------------------------------
    def _on_det(self, msg):
        if self.K is None:
            self.get_logger().warn(
                "uncertainty_node: no camera_info on %s yet - holding. "
                "Intrinsics come from the topic, never from a literal."
                % self.resolve_topic_name("~/camera_info"),
                throttle_duration_sec=5.0)
            return

        self._refresh()
        self._startup_banner()
        stamp = msg.header.stamp

        # MEASURED interval between the frames actually processed, not
        # 1/rate_hz. Clamped because a first frame, or a dropped one, must not
        # turn into a single enormous prediction step.
        dt = (0.0 if self.last_stamp is None
              else (Time.from_msg(stamp)
                    - Time.from_msg(self.last_stamp)).nanoseconds * 1e-9)
        dt = min(max(dt, 1.0 / 60.0), 0.5)
        self.last_stamp = stamp
        self.n_frames += 1
        self.dt_seen.append(dt)

        fx = float(self.K[0, 0])
        dets = list(msg.detections)

        meas, confs, boxes = [], [], []
        for d in dets:
            # Silhouette-bias correction applied ONCE, here, BEFORE anything
            # consumes the radius, so the range, the error and the interaction
            # matrix all see one unbiased number. See depth_fuse.py.
            r_raw = 0.25 * ((d.u_max - d.u_min) + (d.v_max - d.v_min))
            r_px = max(r_raw + self.tune["radius_bias_px"], 1.0)
            meas.append((d.u_center, d.v_center, r_px))
            boxes.append((d.u_min, d.v_min, d.u_max, d.v_max))
            if self.tune["detector_has_score"]:
                c_det = U.c_detector_from_score(d.confidence)
            else:
                c_det = U.c_detector_surrogate(d.u_min, d.v_min,
                                               d.u_max, d.v_max,
                                               self.tune["surrogate_k"])
            if self.tune["nonfinite_conf_min_gain"]:
                confs.append(c_det)                      # NaN stays NaN: missing
            else:
                confs.append(1.0 if not np.isfinite(c_det) else c_det)

        acquired, lost, failures, fell_back = self.tracker.step(
            meas, dt, self.tune["d_max_px"], confs)

        if fell_back and not self.warned_no_scipy:
            self.warned_no_scipy = True
            self.get_logger().warn(
                "uncertainty_node: assignment='hungarian' requested but scipy "
                "is unavailable - GREEDY ran instead. The ablation flag is not "
                "doing what it says.")
        for tid, d_px, dmax, chi2 in failures:
            self.get_logger().warn(
                "uncertainty_node: track %d assoc failed, d=%.1f > d_max=%.1f "
                "(chi2=%.1f > %.1f, dt=%.2f)"
                % (tid, d_px, dmax, chi2, T.CHI2_2DOF_99, dt),
                throttle_duration_sec=2.0)
        for tid in acquired:
            self.get_logger().info("uncertainty_node: track %d acquired" % tid)
        for tid in lost:
            self.get_logger().info(
                "uncertainty_node: track %d lost after %d misses"
                % (tid, self.tune["miss_tolerance"]))

        for tr in self.tracker.tracks:
            self._publish_track(tr, msg.header, dets, meas, confs, boxes, fx)

    def _startup_banner(self):
        """Every quantity the two range branches depend on, once, with units.

        THIS EXISTS BECAUSE BOTH BRANCHES CAN BE INDIVIDUALLY WELL-FORMED AND
        JOINTLY WRONG. Z_stereo reads metres out of the depth image; Z_radius
        is fx*R/r_px. Nothing inside either one can see a bad fx or a fruit
        prior describing a different orchard -- the numbers stay plausible and
        only the DISAGREEMENT between the branches reveals it, by which point
        the reader is debugging an estimator rather than a config.

        MEASURED, the run that motivated this: stereo 0.1837 m against radius
        0.3232 m on one track, a 1.76x gap, from fruit_radius_m = 0.035 (the
        bench world's single 35 mm sphere) applied to a bio-scene fruit of
        0.0202 m. 0.035/0.0202 = 1.73. The prior was the whole error, and it
        was visible in no log line anywhere.

        Printed from the first frame that has both intrinsics and a depth
        image, not from __init__, because neither has arrived by then.
        """
        if self._banner_done or self.K is None or self.depth_res is None:
            return
        self._banner_done = True

        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        R = self.tune["fruit_radius_m"]
        sR = self.tune["fruit_radius_sigma_m"]
        kw, kh = self.K_res if self.K_res else (0, 0)
        dw, dh = self.depth_res

        lines = [
            "RANGE INPUTS, resolved (units stated; nothing below is assumed):",
            "  intrinsics      fx=%.3f px  fy=%.3f px  cx=%.3f px  cy=%.3f px"
            % (fx, fy, cx, cy),
            "  intrinsics from %s, describing %dx%d px"
            % (self.resolve_topic_name("~/camera_info"), kw, kh),
            "  depth image     %dx%d px, 32FC1, METRES" % (dw, dh),
            "  fruit prior     R=%.4f m +/- %.4f m (1 sigma)" % (R, sR),
            "  depth window    %.3f .. %.3f m (floor is a SOFTWARE gate, not "
            "the renderer's near plane)"
            % (self.tune["depth_floor_m"], self.tune["depth_ceil_m"]),
            "  radius branch   Z = fx*R/r_px  ->  %.4f m at r_px=30, "
            "%.4f m at r_px=60"
            % (fx * R / 30.0, fx * R / 60.0),
            "  stereo baseline NOT USED HERE. This node consumes METRIC "
            "depth: with stereo:=true it was triangulated upstream by "
            "stereo_image_proc from the Gemini 305's two imagers, otherwise "
            "it is the render's depth through depth_perturb. Either way no "
            "baseline enters either branch in this node.",
        ]

        # The two failure modes this banner is for, checked rather than left
        # to the reader.
        if self.K_res and (kw, kh) != (dw, dh):
            lines.append(
                "  *** MISMATCH: intrinsics describe %dx%d but the depth image "
                "is %dx%d. fx scales with width, so EVERY radius-branch range "
                "is wrong by %.3fx. ***" % (kw, kh, dw, dh,
                                            float(dw) / max(kw, 1)))
        if not (0.005 <= R <= 0.060):
            lines.append(
                "  *** fruit prior R=%.4f m is outside 5..60 mm, which is not "
                "a tomato. Every radius-branch range is proportionally wrong. "
                "***" % R)

        self.get_logger().info("\n".join(lines))

    def _publish_track(self, tr, header, dets, meas, confs, boxes, fx):
        """One VisualFeatures message for one track."""
        # Which detection, if any, did this track just accept? The track is
        # coasting when misses > 0, and then everything below is a PREDICTION,
        # flagged as such in the message rather than passed off as a
        # measurement.
        i = None
        if tr.misses == 0 and meas:
            i = int(np.argmin([(m[0] - tr.uv[0]) ** 2 + (m[1] - tr.uv[1]) ** 2
                               for m in meas]))

        u, v = tr.uv
        r_px = tr.r
        predicted = tr.misses > 0

        # ---- range, two branches ----------------------------------------
        z_st = sg_st = None
        if self.depth is not None and not predicted:
            z_st, sg_st, n_used, why = DF.masked_depth(
                self.depth, u, v, r_px,
                frac=self.tune["depth_disk_frac"],
                min_px=self.tune["depth_min_px"],
                mad_k=self.tune["depth_mad_k"],
                z_min=self.tune["depth_floor_m"],
                z_max=self.tune["depth_ceil_m"])
            if z_st is None:
                self.get_logger().info(
                    "uncertainty_node: track %d stereo branch down: %s"
                    % (tr.id, why), throttle_duration_sec=5.0)

        sigma_r_px = float(np.sqrt(max(tr.sigma_s()[2, 2], 0.0)))
        z_rad = DF.radius_range(r_px, fx, self.tune["fruit_radius_m"])
        sg_rad = DF.radius_range_sigma(r_px, fx, self.tune["fruit_radius_m"],
                                       sigma_r_px,
                                       self.tune["fruit_radius_sigma_m"])
        z, sigma_z, source, note = DF.fuse(z_st, sg_st, z_rad, sg_rad)
        if source == "FUSED":
            self.get_logger().info(
                "uncertainty_node: track %d range %s" % (tr.id, note),
                throttle_duration_sec=5.0)
            self._publish_range_agreement(tr.id, z_st, sg_st, z_rad, sg_rad,
                                          predicted)

        # ---- confidence --------------------------------------------------
        c_det = confs[i] if i is not None else float("nan")
        c_heat = float("nan")          # no keypoint model exists. D-12.
        c_dep = U.c_depth_from_sigma(sigma_z, self.tune["sigma_z_ref_m"])
        c_tmp = U.c_temporal_from_chi2(tr.last_chi2)

        c, _used, cnote = U.aggregate(
            [c_det, c_heat, c_dep, c_tmp],
            [self.tune["w_detector"], self.tune["w_heatmap"],
             self.tune["w_depth"], self.tune["w_temporal"]])
        if cnote != "ok":
            self.get_logger().info(
                "uncertainty_node: track %d c=%s (%s)"
                % (tr.id, "%.3f" % c if np.isfinite(c) else "NaN", cnote),
                throttle_duration_sec=10.0)

        sigma_s = tr.sigma_s()
        lam = U.schedule_lambda(c, self.tune["lambda_min"],
                                self.tune["lambda_max"],
                                mode=self.tune["gain_mode"],
                                kappa=self.tune["kappa"],
                                trace_sigma=float(np.trace(sigma_s)))
        lam, gnote = U.frame_gain(lam, c_det, i is not None, self.tune["lambda_min"],
                                  self.tune["nonfinite_conf_min_gain"])
        if gnote != "ok":
            self.get_logger().warn("uncertainty_node: track %d %s" % (tr.id, gnote),
                                   throttle_duration_sec=5.0)

        m = VisualFeatures()
        # The ACQUISITION stamp, copied through. See the module header.
        m.header.stamp = header.stamp
        m.header.frame_id = header.frame_id
        m.frame_id = header.frame_id
        m.track_id = tr.id
        m.feature_kind = "uvr"
        m.s = [float(u), float(v), float(r_px)]
        m.sigma_s = [float(x) for x in sigma_s.reshape(-1)]
        m.z = 0.0 if z is None else float(z)
        m.sigma_z = 0.0 if sigma_z is None else float(sigma_z)
        m.z_source = _Z_SOURCE[source]
        m.confidence = float(c)
        m.c_detector = float(c_det)
        m.c_heatmap = float(c_heat)
        m.c_depth = float(c_dep)
        m.c_temporal = float(c_tmp)
        m.predicted = bool(predicted)
        m.n_missed = int(tr.misses)
        self.pub.publish(m)

        self.n_pub += 1
        if np.isfinite(c):
            self.c_seen.append(c)
        self.pub_lambda.publish(Float64(data=float(lam)))
        g = ScheduledGain()
        g.header = m.header
        g.track_id = tr.id
        g.u, g.v = float(u), float(v)
        g.lambda_unc = float(lam)
        g.lambda_min = float(self.tune["lambda_min"])
        g.lambda_max = float(self.tune["lambda_max"])
        # this frame's innovation for this track (track.py frame_chi2): NaN
        # while coasting, the REJECTION's chi2 for a track a refused
        # measurement started -- the inconsistent frames eq. (21) gates
        g.chi2 = float(tr.frame_chi2)
        g.confidence = float(c)
        g.predicted = bool(predicted)
        self.pub_gain.publish(g)

    def _publish_range_agreement(self, track_id, z_st, sg_st, z_rad, sg_rad,
                                 predicted):
        """Both branches and their gap, self-describing. See pub_range."""
        if predicted:
            return
        fields = (("track_id", float(track_id)),
                  ("z_stereo_m", float(z_st)),
                  ("sigma_stereo_m", float(sg_st)),
                  ("z_radius_m", float(z_rad)),
                  ("sigma_radius_m", float(sg_rad)),
                  ("gap_m", abs(float(z_st) - float(z_rad))),
                  # The combined 1-sigma the gap should be judged against.
                  # Both branches are unbiased under their own assumptions, so
                  # under those assumptions the gap is a zero-mean difference
                  # of independent estimates and this is its sigma.
                  ("sigma_combined_m",
                   float(np.hypot(float(sg_st), float(sg_rad)))))
        m = Float64MultiArray()
        m.layout.dim = [
            MultiArrayDimension(label=name, size=1, stride=1)
            for name, _v in fields]
        m.data = [v for _n, v in fields]
        self.pub_range.publish(m)

    def _summary(self):
        """The numbers that say whether this node ran as designed."""
        if not self.dt_seen:
            self.get_logger().warn(
                "uncertainty_node: no detections in the last 10 s on %s"
                % self.resolve_topic_name("~/detections"))
            return
        dts = np.array(self.dt_seen)
        cs = np.array(self.c_seen) if self.c_seen else np.array([float("nan")])
        self.get_logger().info(
            "uncertainty_node over %d frames: dt %.3f..%.3f s (mean %.3f, "
            "%.2f Hz) | c %.3f..%.3f (mean %.3f) | tracks=%d msgs=%d"
            % (dts.size, dts.min(), dts.max(), dts.mean(), 1.0 / dts.mean(),
               np.nanmin(cs), np.nanmax(cs), np.nanmean(cs),
               len(self.tracker.tracks), self.n_pub))
        self.dt_seen = []
        self.c_seen = []


def main(args=None):
    RT.init(args)
    node = UncertaintyNode()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
