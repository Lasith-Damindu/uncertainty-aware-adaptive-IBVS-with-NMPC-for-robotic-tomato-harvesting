#!/usr/bin/env python3
"""Detect ripe tomatoes in the simulated Gemini 305 colour stream.

This is the SHARED front end for both servo laws, and keeping it shared is the
whole point: if IBVS and PBVS were fed by different detectors, any difference
in their behaviour could be blamed on perception rather than on the control
law, and the comparison would prove nothing. Both read this node's output, and
so does ua_ibvs_perception/uncertainty_node.

WHY NOT REUSE THE YOLO DETECTOR
It is a YOLO detector for the 5-class Potato-Detection-11 model, pointed at
potatoes on a table. There is no tomato in that model's class list, and no
trained tomato weights in this workspace. Colour segmentation is the honest
choice for simulated fruit: the simulated tomatoes are a flat saturated red on
green foliage, which is precisely the case where HSV thresholding is not a
shortcut but the correct tool. It also runs in a couple of ms on the Jetson
rather than competing with the renderer for the GPU.

It DOES publish potato_arm_msgs/PotatoDetectionArray - the workspace's
existing message - rather than inventing a new one, so the fields mean what
they already mean elsewhere:
    u_center/v_center, u_min..v_max   image-plane feature, what IBVS uses
    table_x/y/z_m + table_frame_valid 3D point in base_link, what PBVS uses
    long_axis_m/short_axis_m          fruit diameter, checked against the
                                      gripper span before a grasp
The "table" prefix is inherited vocabulary; here it means the arm's base_link
frame, which is what those fields have always carried.

TWO STREAMS, ON PURPOSE. The camera is an Orbbec Gemini 305 (DESIGN_DECISIONS
D-55). Image features come from its COLOUR stream, which is the left stereo
imager, and the 3D point from its DEPTH stream, registered to that imager -
stereo-matched with stereo:=true, the render's depth through depth_perturb
otherwise. The two fail differently, because on the real device they do: the
colour image keeps forming where stereo cannot produce a disparity (inside the
operating floor, on untextured skin, in the band the right imager cannot see).
So this node will happily keep producing image features after it has stopped
being able to produce a 3D position, and that asymmetry is exactly what the
IBVS/PBVS comparison is meant to expose. When depth is unavailable the
detection is still published, with table_frame_valid = false. z_min_m/z_max_m
are set by the launch files from the 305's operating range (gemini305.yaml).

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-08)
---------------------------------------------------
* dynamic_reconfigure is gone; ROS 2 node parameters ARE that mechanism, and
  rqt_reconfigure drives them directly. The 41 tunables now live in params.py
  with their ranges and descriptions. Earlier definitions remain in git history.
* The ROS 1 callback CLAMPED contradictory values (vote_drop >= vote_needed,
  n_lo > n_hi, an even morphology kernel) and warned. A ROS 2 parameter
  callback cannot rewrite the value it is handed, and clamping behind the
  user's back would leave `ros2 param get` disagreeing with what the detector
  actually uses. Such a set is now REFUSED, with the measured value and the
  bound it violated in the reason string. At STARTUP the same checks still
  clamp, because a declaration cannot be refused -- a broken preset must not
  stop the node coming up.
* `msg.K` -> `msg.k`, and `CameraInfo.D/K/R/P` -> `.d/.k/.r/.p`.
* `latch=True` -> a TRANSIENT_LOCAL durability QoS.
* `get_num_connections()` -> `get_subscription_count()`.
* rospy's `buff_size` has no rclpy equivalent; the stale-frame failure it
  guarded against is handled by a depth-1 sensor QoS, which drops old samples
  rather than queuing them, plus the stamp-indexed depth buffer that was
  already here.
"""
import collections
import json
import math
import os
import time

import numpy as np
from visual_servo_core import depth_image as DEPTH
import rclpy
from visual_servo_core import node_runtime as RT
import tf2_ros
import yaml
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.clock import Clock, ClockType
from ament_index_python.packages import get_package_share_directory
from .deferred_frames import DeferredFrames
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger

from potato_arm_msgs.msg import PotatoDetection, PotatoDetectionArray
from visual_servo_core import blob_gate as BGATE
from visual_servo_core import blob_geom as G
from visual_servo_core import blob_split as S

from tomato_detector import params as P

# cv2 arrives through blob_split, which guards the import - see its header for
# why. Without it the detector still classifies blobs and still REPORTS
# clusters; it just cannot split them, and it says so in the log.
cv2 = S.cv2
HAVE_CV2 = S.HAVE_CV2
_CV2_ERR = S.CV2_ERR
split_blob = S.split_blob

# Depth-1 BEST_EFFORT: keep the newest sample, drop the rest. CORRECT for the
# IMAGE, which drives the processing tick -- an image the arm has already moved
# past is worthless, so the newest is the only one worth having.
SENSOR_QOS = QoSProfile(depth=1,
                        reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)

# A DEEPER QUEUE FOR ~/depth WAS TRIED AND REVERTED -- DO NOT RE-ADD BLINDLY.
# `_depth_for` looks the depth frame up BY STAMP, so a depth frame evicted by a
# depth-1 queue can never be found and its RGB partner loses depth for good.
# Raising this subscription (and depth_perturb's) to 10 fixed that and STALLED
# GAZEBO: gz_ros2_control never returned from its robot_description fetch, the
# world never stepped, and all three controller spawners died FATAL. A/B on the
# same command: depth=10 -> stalled 2 of 2; depth=1 -> controllers up, RTF
# 0.146. See depth_perturb.py's SENSOR_QOS block for the full record.
#
# The queue was also the lesser problem: depth arrives a MEASURED +264.6 ms
# after its co-stamped RGB partner (7 of 7 pairs, 166 ms frame period), so the
# skew is always one frame and never zero. Fix the ORDERING, not the queue.
# The ROS 1 `latch=True`: a late subscriber still gets the last message.
LATCHED_QOS = QoSProfile(depth=1,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)


def _secs(stamp):
    """builtin_interfaces/Time -> float seconds.

    Skew arithmetic below is all differences of stamps that came off the same
    render, so float seconds is precise enough and far more readable than
    rclpy Time algebra at every use site.
    """
    return stamp.sec + stamp.nanosec * 1e-9


def hsv_from_rgb(rgb):
    """RGB->HSV. H in [0,180) to match OpenCV's convention, S and V in [0,255].

    cv2.cvtColor when cv2 is present (0.34 ms), the hand-written numpy path
    when it is not (25.5 ms). See label_blobs for why the difference matters
    to the CONTROL LOOP and not just to the CPU budget.

    The hand-written path exists because importing cv2 alongside a camera
    vendor's Python SDK has crashed this workspace before (project memory).
    That risk is on the HARDWARE path; this node is sim-only and blob_split
    already imports cv2 unconditionally here, so using it is not adding a
    dependency -- it is stopping us paying 25 ms to avoid one we already have.
    """
    if HAVE_CV2:
        h = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
        return (h[..., 0].astype(np.float32),
                h[..., 1].astype(np.float32),
                h[..., 2].astype(np.float32))
    return _hsv_from_rgb_py(rgb)


def _hsv_from_rgb_py(rgb):
    """The cv2-free fallback. Same convention, ~75x slower."""
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=-1)
    mn = a.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-6
    ri = nz & (mx == r)
    gi = nz & (mx == g)
    bi = nz & (mx == b)
    h[ri] = ((g[ri] - b[ri]) / d[ri]) % 6.0
    h[gi] = (b[gi] - r[gi]) / d[gi] + 2.0
    h[bi] = (r[bi] - g[bi]) / d[bi] + 4.0
    h = h * 30.0                       # 60 deg steps -> 0..180
    s = np.zeros_like(mx)
    s[mx > 1e-6] = d[mx > 1e-6] / mx[mx > 1e-6]
    return h, s * 255.0, mx * 255.0


def label_blobs(mask, min_px):
    """Connected components. cv2 when it is available, pure Python when not.

    THE PURE-PYTHON PATH COSTS 46 ms A FRAME. Measured on this Jetson at
    640x360 (bench_detector.py, nvpmodel 0): label_blobs 46.4 ms and
    hsv_from_rgb 25.5 ms, i.e. 97% of a 73.7 ms detector. cv2's equivalents
    are 0.45 ms and 0.34 ms -- a 29x speedup on the whole node.

    That is not a micro-optimisation here, it is a STABILITY fix. The servo
    law steps by dq = -lambda * pinv(Js) @ e * dt, so the step scales with the
    frame interval: at 2.5 Hz it takes steps 1.6x larger than at 4 Hz for the
    same error, and the vertical axis (the weak one -- FINDINGS.md section 4)
    limit-cycles instead of converging. Restoring the frame rate restores the
    margin without touching a single gain.

    The original two-pass labeller is kept below and still runs when cv2 is
    missing, because this node must not be the reason a launch dies -- see the
    guarded import at the top of the module.

    Returns a list of (pixel_count, us, vs) sorted biggest first, identically
    in both paths.
    """
    if HAVE_CV2:
        m = np.ascontiguousarray(mask.astype(np.uint8))
        n, lab, stats, _cent = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
        out = []
        for i in range(1, n):                       # 0 is the background
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            # Crop to the component's own bounding box before np.nonzero:
            # scanning the whole 640x360 label image once per blob is what
            # makes the naive version of this slower than the labeller itself.
            x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            vs, us = np.nonzero(lab[y:y + h, x:x + w] == i)
            out.append((area, (us + x).astype(np.int64),
                        (vs + y).astype(np.int64)))
        out.sort(key=lambda t: -t[0])
        return out
    return _label_blobs_py(mask, min_px)


def _label_blobs_py(mask, min_px):
    """Tiny two-pass connected-component labeller (4-connectivity).

    The cv2-free fallback. Note it is 4-connected where cv2 above is 8-, so a
    diagonally-touching pair splits here and merges there; on round fruit that
    difference has never changed a verdict, but it is a real difference and
    not a rounding one."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for v in range(h):
        row = mask[v]
        for u in np.nonzero(row)[0]:
            up = labels[v - 1, u] if v > 0 else 0
            lf = labels[v, u - 1] if u > 0 else 0
            if up and lf:
                labels[v, u] = min(up, lf)
                union(up, lf)
            elif up or lf:
                labels[v, u] = up or lf
            else:
                labels[v, u] = nxt
                parent.append(nxt)
                nxt += 1

    if nxt == 1:
        return []
    flat = labels.reshape(-1)
    nzi = np.nonzero(flat)[0]
    roots = np.array([find(x) for x in flat[nzi]])
    out = []
    for r in np.unique(roots):
        idx = nzi[roots == r]
        if idx.size < min_px:
            continue
        vs, us = np.divmod(idx, w)
        out.append((idx.size, us, vs))
    out.sort(key=lambda t: -t[0])
    return out


def _f(x, fmt="%.2f"):
    """Format a value that may legitimately be unknown."""
    return "n/a" if x is None else fmt % x


def sanitise(c, log=None):
    """Fix contradictory tunings, returning (clean_dict, [messages]).

    Used at STARTUP only. A live `ros2 param set` that would produce any of
    these is refused instead -- see validate() and the port note in the module
    header.
    """
    c = dict(c)
    msgs = []
    # Odd kernels only -- cv2 requires it and silently misbehaves otherwise.
    for k in ("morph_close_px", "morph_open_px"):
        if c[k] > 0 and c[k] % 2 == 0:
            c[k] += 1
            msgs.append("%s must be odd for cv2; raised to %d" % (k, c[k]))
    # vote_drop >= vote_needed removes the vote's own hysteresis, which is the
    # one thing the N-of-M vote exists to provide.
    if c["vote_drop"] >= c["vote_needed"]:
        c["vote_drop"] = max(0, c["vote_needed"] - 1)
        msgs.append("vote_drop must be < vote_needed for the N-of-M vote to "
                    "be hysteretic; clamped to %d" % c["vote_drop"])
    if c["n_lo"] > c["n_hi"]:
        c["n_lo"] = c["n_hi"]
        msgs.append("n_lo > n_hi inverts the Schmitt trigger; clamped n_lo to "
                    "%.3f" % c["n_lo"])
    if c["r_obs_min_m"] >= c["r_obs_max_m"]:
        c["r_obs_max_m"] = c["r_obs_min_m"] + 0.001
        msgs.append("empty radius window; raised r_obs_max_m to %.4f"
                    % c["r_obs_max_m"])
    if log is not None:
        for m in msgs:
            log.warn("detector: " + m)
    return c, msgs


def validate(c):
    """(ok, reason) for a PROSPECTIVE tuning. Every reason carries the
    measured value and the bound it was compared against, per the workspace
    logging convention."""
    for k in ("morph_close_px", "morph_open_px"):
        if c[k] > 0 and c[k] % 2 == 0:
            return False, ("%s=%d must be ODD (cv2 kernels are); nearest "
                           "legal values %d and %d" % (k, c[k], c[k] - 1,
                                                       c[k] + 1))
    if c["vote_drop"] >= c["vote_needed"]:
        return False, ("vote_drop=%d >= vote_needed=%d would remove the "
                       "N-of-M vote's hysteresis; vote_drop must be < %d"
                       % (c["vote_drop"], c["vote_needed"], c["vote_needed"]))
    if c["n_lo"] > c["n_hi"]:
        return False, ("n_lo=%.3f > n_hi=%.3f inverts the Schmitt trigger"
                       % (c["n_lo"], c["n_hi"]))
    if c["r_obs_min_m"] >= c["r_obs_max_m"]:
        return False, ("empty radius window: r_obs_min_m=%.4f >= "
                       "r_obs_max_m=%.4f" % (c["r_obs_min_m"],
                                             c["r_obs_max_m"]))
    return True, ""


class TomatoDetector(Node):
    def __init__(self):
        super().__init__("tomato_detector")

        # Ripe-tomato red wraps around hue 0, so the hue test is an OR of the
        # two ends rather than a single interval - the classic way this
        # threshold is got wrong. Defaults are deliberately loose on hue and
        # tight on saturation: the distractors here are foliage and a grey
        # backdrop, both of which are unsaturated, so S is what actually
        # separates fruit from scene.
        #
        # EVERY tunable is owned by params.py and installed by _install_cfg,
        # which runs once here BEFORE any subscriber exists, so no frame is
        # ever processed against an unset value. There are deliberately no
        # duplicate defaults in this file to drift from that table.
        self.h1_lo = self.h1_hi = self.h2_lo = self.h2_hi = None
        self.s_min = self.s_hi = None
        # 25, NOT 40. This is a SIZE parameter as much as a colour one, and 40
        # was quietly shrinking every blob.
        #
        # A lit sphere's lower rim curves away from the light and falls to near
        # the material's ambient (0.20 0.01 0.01), so V there is barely above
        # 40 - the shaded crescent was being thresholded away while staying
        # perfectly red in hue and saturation. That truncates the silhouette
        # from below, which is why the measured blob centroid also sat ~3 px
        # ABOVE where projection said it should.
        #
        # It matters because the servo turns the blob's RADIUS into range
        # (Z = fx*R/r), so a blob biased small reads as a fruit that is
        # further away, and the servo converges too close. MEASURED against
        # ground truth, fruit on the optical axis at known depth:
        #
        #   val_min   radius deficit vs geometry   range error at 0.215 m
        #      40        -2.7 px (grew to -12)          +15 mm
        #      25        -0.6 px, flat over 0.17..0.25 m  +5 mm
        #
        # and the centroid residual fell from -3..-12 px to -0.5 px, which is
        # what confirms the projection model was right all along. Loosening
        # SATURATION instead does not work - it bottoms out at -2.0 px and
        # starts admitting background. Bleed at val_min 25 is zero pixels: the
        # distractors here are green foliage and a grey backdrop with S ~ 1-2,
        # nowhere near the sat_min of 110, so there is a wide margin to spend.
        self.v_min = None        # params.py: v_lo, default 25 for the reason above
        self.v_max = None
        self.min_px = None
        # THE FIXED PIXEL CAP IS GONE. It used to drop any blob wider than
        # ~max_blob_radius_px (50) as "several fruit". That is wrong by
        # construction: apparent size is fx*R/Z, so a SINGLE fruit passes 50 px
        # at Z = fx*R/50 = 0.140 m on this rig - inside the region the gripper
        # has to work in. The cap therefore blinded the servo exactly where it
        # needed to see.
        #
        # It is replaced by a scale-free test: n = area / (pi*r_exp**2) with
        # r_exp = fx*R/Z from the DEPTH image, plus shape (solidity,
        # circularity) to tell one fat fruit from two touching ones. Merged
        # blobs are now SPLIT rather than dropped. See blob_geom.py for the
        # formulation and test_blob_geom.py for the geometry it rests on.
        # THE BELIEF, and it is only a belief. In the plantation scene the 18
        # fruit span R = 10.80..22.97 mm, so no scalar is correct for all of
        # them and three of them cannot pass an n gate at any noise level.
        # That is why gate_mode defaults to GATE_RADIUS, which needs no prior.
        self.fruit_d = None
        self.depth_min = None
        self.depth_max = None

        # ---- structural parameters: not tunable live ---------------------
        # base_frame is structural, not a tuning knob: changing it live would
        # silently re-frame every 3D point mid-run. It stays a launch param.
        self.declare_parameter("base_frame", "base_link")
        # Retain the old parameter for launch compatibility, but never block
        # an image callback. Deferral has explicit source-age and wall budgets.
        self.declare_parameter("tf_wait_s", 0.5)
        with open(os.path.join(get_package_share_directory("tomato_detector"),
                               "config", "tf_processing.yaml")) as fh:
            tf_defaults = yaml.safe_load(fh)["/**"]["ros__parameters"]
        tf_config = {key: self.declare_parameter(key, value).value
                     for key, value in tf_defaults.items()}
        self._pending = DeferredFrames(tf_config["max_pending_images"],
            tf_config["tf_pending_max_age_s"], tf_config["tf_pending_wall_timeout_s"],
            tf_config["tf_latest_max_skew_s"])
        poll_period = tf_config["tf_poll_period_wall_s"]
        if not math.isfinite(poll_period) or not 0 < poll_period < tf_config["tf_pending_wall_timeout_s"]:
            raise ValueError("TF poll period must be positive and below the wall watchdog")
        self._tf_lags = collections.deque(maxlen=1000)
        self._processing_durations = collections.deque(maxlen=1000)
        self._image_callback_durations = collections.deque(maxlen=1000)
        self._tf_mode = "missing"
        self._detector_stats = collections.Counter()
        self._processing_wall_start = time.monotonic()
        self._processing_ros_start = None
        # Largest image-to-depth stamp difference that still counts as the same
        # observation.
        #
        # 0.06 s WAS CORRECT UNDER GAZEBO CLASSIC AND IS NOT UNDER FORTRESS.
        # There, colour and depth came from one render and carried IDENTICAL
        # stamps -- measured, 72 of 72 -- so any tolerance under a frame period
        # worked and the guard only ever caught a genuinely late frame.
        #
        # THAT PARAGRAPH USED TO SAY the renderer emits the two streams as
        # separate sensor updates and "skips them INDEPENDENTLY" when it falls
        # behind. THAT WAS WRONG, and it is worth keeping the correction
        # because the wrong diagnosis is what set this tolerance.
        #
        # RE-MEASURED 2026-09-02, arm:=potato_arm, RTF 0.135, sampling the
        # gz-transport topics AHEAD of the bridge:
        #
        #     gz colour 16 msgs | gz depth 16 | gz points 16
        #                                            (same 20 s window)
        #
        # The simulator emits all three in LOCKSTEP. It never skipped anything.
        # Behind the bridge, over 30 s:
        #
        #     ROS colour image_raw   6.02 Hz   (nominal)
        #     ROS depth image_raw    2.41 Hz   (60% of frames lost)
        #     co-stamped pairs: stamps IDENTICAL, depth arriving 31.7 ms EARLY
        #
        # So the streams do share a stamp, depth is not late, and the loss was
        # in delivery: two RGB frames in three had no depth partner AT ALL, and
        # the lookup below then returned the adjacent render. That is why the
        # skew was always EXACTLY one frame period and never 0.332 or 0 -- a
        # signature that should have ruled out independent skipping, which
        # would have produced a mixture.
        #
        # The cause was config/gz_bridge.yaml carrying the point cloud: ~3.7 MB
        # per frame, about 70% of the bridge's image payload, with
        # `Subscription count: 0`. That entry is gone; see the note there.
        #
        # The default stays just over ONE FRAME PERIOD at 6 Hz for now: it is
        # the tolerance every existing result was produced under, and lowering
        # it in the same change that removed the points bridge would confound
        # the two. THE ORIGINAL RULE STILL HOLDS -- a skewed depth frame is
        # worse than none -- and what the tolerance costs is REPORTED rather
        # than assumed: see the pairing summary in _report_z_fail.
        #
        # NOW THAT THE DELIVERY LOSS IS FIXED, this should come back DOWN
        # toward the 0.06 s that was correct under Classic. Do it as its own
        # change, against a measured pairing percentage, not as a side effect.
        #
        # See docs/migration/ROS2_PORT.md M-24 and DESIGN_DECISIONS.md D-23.
        self.declare_parameter("depth_max_skew_s", 0.20)
        # Horizontal FOV, used ONLY to synthesise intrinsics if the camera
        # never sends a CameraInfo. See _ensure_K. A negative value (the
        # default) means "the Gemini 305's colour HFOV from gemini305.yaml",
        # read once here, so there is no second copy of the FOV to drift.
        self.declare_parameter("hfov_rad", -1.0)
        # How long to wait for a REAL CameraInfo before falling back to the
        # synthesised one. Without this the fallback fires on the very first
        # frame, which means a publisher that is merely slower to come up than
        # the camera never gets a chance - and the warning it prints then reads
        # like a fault when it is only a race. 0 restores the old
        # synthesise-immediately behaviour.
        self.declare_parameter("info_wait_s", 15.0)
        self.declare_parameter("tuned_yaml", "")

        self.base_frame = self.get_parameter("base_frame").value
        if float(self.get_parameter("tf_wait_s").value) != 0.5:
            self.get_logger().warn("tf_wait_s is obsolete; use tf_pending_max_age_s and tf_pending_wall_timeout_s")
        self.depth_max_skew = float(self.get_parameter("depth_max_skew_s").value)
        self.hfov = float(self.get_parameter("hfov_rad").value)
        if self.hfov <= 0.0:
            from visual_servo_core.vs_common import load_camera_spec
            self.hfov = math.radians(float(load_camera_spec()["color"]["hfov_deg"]))
        self.info_wait = float(self.get_parameter("info_wait_s").value)
        self._info_deadline = None

        # How much depth ONE fruit's own visible surface can span: the cap of a
        # sphere is a radius deep, and the sensor adds noise on top. A window
        # this wide cannot straddle fruit AND background, which is what makes
        # the near-surface estimate work.
        self.depth_spread = None       # params.py: depth_spread_m
        self.publish_debug = True      # params.py: publish_debug_image

        # Gating thresholds live in params.py and reach the decision logic
        # through GateBank.configure().
        self.gate = {}
        self.bank = BGATE.GateBank()
        # Last verdict per blob-ish key, so a REPEATED verdict is throttled but
        # a CHANGED one always prints. See _say.
        self._last_said = {}
        self.diag = []
        # Why depth was unavailable, by cause. Depth loss degrades the size
        # gating to shape alone, so when it happens it needs to be attributable
        # rather than merely visible as "Z=n/a".
        self._z_fail = collections.Counter()
        # How well the two streams actually pair, this run. `exact` is a
        # co-stamped depth frame (what Classic always gave); `skewed` is one
        # from an adjacent render, accepted under depth_max_skew_s. The ratio
        # is the honest cost of that tolerance and is reported periodically.
        self._pair_exact = 0
        self._pair_skewed = 0
        self._pair_skews = []
        self.K = None
        self.K_res = None
        self._K_res_warned = None
        self.K_from_info = False
        self._info_published = False
        # Recent depth frames as (stamp, array), newest last. A BUFFER rather
        # than "the latest one" because the two callbacks race - see
        # _depth_for. 6 frames is a second of history at 6 Hz.
        self.depth_buf = collections.deque(maxlen=6)

        # ---- the live tuning --------------------------------------------
        # Preset first, so a saved tune becomes the DECLARED default rather
        # than an immediate override of it.
        self.cfg = None
        self._cfg_seen = None
        P.declare_all(self, self._load_tuned())
        raw = {n: self.get_parameter(n).value for n in P.TUNABLE_NAMES}
        clean, _msgs = sanitise(raw, log=self.get_logger())
        self._install_cfg(clean, first=True)
        # Push any startup clamp back onto the parameters, so `ros2 param get`
        # and the detector's actual behaviour can never disagree.
        fixed = [rclpy.parameter.Parameter(k, value=P.CASTS[k](v))
                 for k, v in clean.items() if raw[k] != v]
        if fixed:
            self.set_parameters(fixed)
        self.add_on_set_parameters_callback(self._on_param_set)

        # One node, one executor. A spin_thread listener using THIS node is
        # removed from its executor when RT.spin adds the node to another one.
        self.tf_buf = tf2_ros.Buffer(node=self)
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self, spin_thread=False)
        self._processing_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(poll_period, self._process_pending, clock=self._processing_clock)

        self.pub = self.create_publisher(PotatoDetectionArray, "~/detections", 1)
        self.pub_timing = self.create_publisher(String, "~/timing", 10)   # T5.2
        # Republish whatever intrinsics were actually used. The servo laws need
        # the same fx/cx/cy to build their interaction matrix, and having them
        # read THIS rather than the camera guarantees the two cannot disagree -
        # and works whether the intrinsics were received or synthesised.
        self.info_pub = self.create_publisher(CameraInfo, "~/camera_info_used",
                                              LATCHED_QOS)
        # Always advertised; whether anything is RENDERED is decided per frame
        # by the subscription count and the rate cap, not by a launch flag.
        self.dbg = self.create_publisher(Image, "~/debug_image", 1)
        self.mask_pub = self.create_publisher(Image, "~/mask_image", 1)
        self._last_dbg = None

        # -------------------------------------------------------- metrics
        # Individual Float64 topics rather than one custom message, because
        # rqt_plot can put several of these on one set of axes -- and plotting
        # n_hi/n_lo alongside n is exactly how the threshold lines get drawn,
        # with no custom rqt plugin.
        self._m = {k: self.create_publisher(Float64, "~/metrics/" + k, 1)
                   for k in ("n", "n_hi", "n_lo", "r_meas", "r_meas_raw",
                             "r_exp", "z", "r_obs_mm", "r_obs_min_mm",
                             "r_obs_max_mm", "score", "accepted",
                             "n_tracks", "n_accepted")}
        # Everything, for every track, for the overlay and for logging.
        self.metrics_pub = self.create_publisher(String, "~/metrics_json", 1)

        self.create_service(Trigger, "~/save_tuned", self._save_tuned)

        self._last_summary = 0.0
        self._frames = 0
        self._accept_hist = collections.deque(maxlen=200)

        self.create_subscription(CameraInfo, "~/camera_info", self._on_info, 1)
        self.create_subscription(Image, "~/depth", self._on_depth, SENSOR_QOS)
        self.create_subscription(Image, "~/image", self._on_image, SENSOR_QOS)
        self.create_timer(10.0, self._report_z_fail)

        self.get_logger().info(
            "tomato_detector: image=%s depth=%s info=%s"
            % (self.resolve_topic_name("~/image"),
               self.resolve_topic_name("~/depth"),
               self.resolve_topic_name("~/camera_info")))

    # ------------------------------------------------------------ live config
    def _on_param_set(self, params):
        """Parameter callback. Runs BEFORE the values are applied, on the
        executor thread, while _on_image may be running.

        ATOMICITY. A mask built from half the old bounds and half the new is an
        unreproducible bug, so the whole tuning is published as a single dict
        that _on_image binds ONCE per frame (see `c = self.cfg` at the top of
        the gating section). Rebinding one reference is atomic under the GIL;
        mutating fifteen attributes in place is not.
        """
        prospective = dict(self.cfg)
        touched = False
        for p in params:
            if p.name in P.TUNABLE_NAMES:
                prospective[p.name] = p.value
                touched = True
        if not touched:
            return SetParametersResult(successful=True)

        ok, reason = validate(prospective)
        if not ok:
            self.get_logger().warn("detector: REFUSED parameter set: " + reason)
            return SetParametersResult(successful=False, reason=reason)

        self._install_cfg(prospective)
        return SetParametersResult(successful=True)

    def _install_cfg(self, c, first=False):
        self.cfg = dict(c)
        # Mirror onto the attributes the rest of the node already uses.
        self.h1_lo, self.h1_hi = c["h1_lo"], c["h1_hi"]
        self.h2_lo, self.h2_hi = c["h2_lo"], c["h2_hi"]
        self.s_min, self.v_min, self.v_max = c["s_lo"], c["v_lo"], c["v_hi"]
        self.min_px = c["min_blob_px"]
        self.fruit_d = 2.0 * c["fruit_radius_m"]
        self.depth_min, self.depth_max = c["z_min_m"], c["z_max_m"]
        self.depth_spread = c["depth_spread_m"]
        self.publish_debug = c["publish_debug_image"]
        self.gate = {"n_min": c["n_hi"], "n_cluster": c["n_cluster"],
                     "solidity_min": c["solidity_min"],
                     "circ_min": c["circularity_min"]}

        self.bank.configure(
            mode=int(c["gate_mode"]),
            n_hi=c["n_hi"], n_lo=c["n_lo"],
            r_obs_min_m=c["r_obs_min_m"], r_obs_max_m=c["r_obs_max_m"],
            r_obs_hyst_m=c["r_obs_hyst_m"],
            solidity_min=c["solidity_min"], circ_min=c["circularity_min"],
            shape_veto=c["shape_veto"],
            ema_alpha_r=c["ema_alpha_r"], ema_alpha_z=c["ema_alpha_z"],
            use_median=c["use_median"],
            vote_window=int(c["vote_window"]),
            vote_needed=int(c["vote_needed"]),
            vote_drop=int(c["vote_drop"]),
            max_misses=int(c["max_misses"]),
            assoc_radius_px=c["assoc_radius_px"],
            confirm_hits=int(c["confirm_hits"]),
            ego_motion=bool(c["ego_motion"]),
            max_misses_moving=int(c["max_misses_moving"]),
            reassoc_radius_m=c["reassoc_radius_m"],
            reassoc_size_tol=c["reassoc_size_tol"],
            reassoc_hue_tol=c["reassoc_hue_tol"],
            reassoc_memory_s=c["reassoc_memory_s"],
            moving_eps_m=c["moving_eps_m"], moving_eps_rad=c["moving_eps_rad"])

        if first or self._cfg_seen is None:
            self.get_logger().info(
                "detector: gate_mode=%s  %s  cv2 %s"
                % ("RADIUS" if c["gate_mode"] else "N",
                   ("R_obs %.1f..%.1f mm (hyst %.1f)"
                    % (1000 * c["r_obs_min_m"], 1000 * c["r_obs_max_m"],
                       1000 * c["r_obs_hyst_m"]))
                   if c["gate_mode"] else
                   ("n_hi=%.2f n_lo=%.2f" % (c["n_hi"], c["n_lo"])),
                   "available" if HAVE_CV2 else
                   "MISSING (%s) - clusters cannot be split, and morphology "
                   "is disabled" % _CV2_ERR))
            self.get_logger().info(
                "detector: stability EMA r=%.2f z=%.2f median=%s vote %d-of-%d "
                "(drop<%d) confirm=%d coast=%d | ego_motion=%s coast_moving=%d "
                "reassoc %.3f m size %.2f hue %.0f memory %.0f s"
                % (c["ema_alpha_r"], c["ema_alpha_z"], c["use_median"],
                   c["vote_needed"], c["vote_window"], c["vote_drop"],
                   c["confirm_hits"], c["max_misses"], c["ego_motion"],
                   c["max_misses_moving"], c["reassoc_radius_m"],
                   c["reassoc_size_tol"], c["reassoc_hue_tol"], c["reassoc_memory_s"]))
        else:
            diff = ["%s %s->%s" % (k, self._cfg_seen[k], v)
                    for k, v in sorted(c.items())
                    if k in self._cfg_seen and self._cfg_seen[k] != v]
            if diff:
                self.get_logger().info(
                    "detector: reconfigured: %s" % ", ".join(diff))
        self._cfg_seen = dict(c)

    # ------------------------------------------------------- preset save/load
    def _tuned_path(self):
        explicit = self.get_parameter("tuned_yaml").value
        if explicit:
            return explicit
        # ROS 1 defaulted this under the package's source tree, which an
        # installed ament_python package does not have. The state directory is
        # the ROS 2 equivalent of a writable per-user location.
        base = os.path.join(os.path.expanduser("~"), ".ros",
                            "tomato_detector")
        return os.path.join(base, "%s_tuned.yaml"
                            % self.get_name().strip("/"))

    def _load_tuned(self):
        """Read a previously saved preset, to be used as the DECLARED default.

        Done this way rather than by setting parameters after declaration
        because that would briefly run the detector on the table defaults and
        emit a spurious 'reconfigured' line on every launch.
        """
        path = self._tuned_path()
        if not os.path.isfile(path):
            self.get_logger().info(
                "detector: no tuned preset at %s, using params.py defaults"
                % path)
            return {}
        try:
            with open(path) as fh:
                data = yaml.safe_load(fh) or {}
        except Exception as exc:                        # noqa: BLE001
            self.get_logger().warn(
                "detector: could not read %s (%s); using params.py defaults"
                % (path, exc))
            return {}
        data = {k: v for k, v in data.items() if k in P.TUNABLE_NAMES}
        self.get_logger().info(
            "detector: loaded %d tuned parameters from %s" % (len(data), path))
        return data

    def _save_tuned(self, _req, resp):
        path = self._tuned_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                fh.write("# Written by %s at t=%.1f. Reloaded automatically "
                         "on the next launch.\n"
                         % (self.get_name(),
                            self.get_clock().now().nanoseconds * 1e-9))
                yaml.safe_dump(dict(self.cfg), fh, default_flow_style=False,
                               sort_keys=True)
        except Exception as exc:                        # noqa: BLE001
            self.get_logger().error("detector: save failed: %s" % exc)
            resp.success = False
            resp.message = str(exc)
            return resp
        self.get_logger().info(
            "detector: saved %d parameters to %s" % (len(self.cfg), path))
        resp.success = True
        resp.message = path
        return resp

    def _say(self, key, state, msg, *args, **kw):
        """Log msg, but only when this key's state CHANGED or 5 s have passed.

        A plain throttled warn hides the first occurrence of a new verdict
        behind an older, unrelated one; keying on the verdict means a blob that
        flips ACCEPT -> CLUSTER always says so immediately, while a blob that
        keeps reporting the same thing stays quiet."""
        now = self.get_clock().now().nanoseconds * 1e-9
        prev_state, prev_t = self._last_said.get(key, (None, -1e9))
        if state != prev_state or (now - prev_t) >= 5.0:
            log = self.get_logger()
            if kw.get("warn"):
                fn = log.warn
            elif kw.get("debug"):
                fn = log.debug
            else:
                fn = log.info
            fn(msg % args if args else msg)
            self._last_said[key] = (state, now)

    # ------------------------------------------------------------- reporting
    def _log_events(self, events):
        """INFO for STATE TRANSITIONS ONLY -- the whole log-spam fix.

        Per-frame blob detail is debug (off by default). What reaches INFO is:
        first lock, release, and retirement. Each line still carries the
        measured value and the threshold it was compared against, per the
        workspace logging convention.
        """
        for tid, old, new, why in events:
            t = next((x for x in self.bank.tracks if x.id == tid), None)
            nums = ""
            if t is not None:
                nums = (" R_obs=%s mm r=%.1f px Z=%s n=%s"
                        % (("%.2f" % (1000.0 * t.r_obs)) if t.r_obs else "n/a",
                           t.r or -1.0,
                           ("%.3f" % t.z) if t.z else "n/a",
                           ("%.2f" % t.n) if t.n is not None else "n/a"))
            if new == BGATE.ACCEPT:
                self.get_logger().info(
                    "track %d LOCK (%s)%s | window %s"
                    % (tid, why, nums, self._window_str()))
            elif old == BGATE.ACCEPT and new == "LOST":
                self.get_logger().info(
                    "track %d RETIRED after %s%s" % (tid, why, nums))
            elif new == "REASSOC":
                self.get_logger().info(
                    "track %d RE-ASSOCIATED (%s, %s; camera %s)%s"
                    % (tid, "was coasting" if old == "COAST" else "was retired", why,
                       "moving" if self.bank.moving else "still", nums))
            elif new == BGATE.REJECT:
                self.get_logger().info(
                    "track %d RELEASED (%s)%s | window %s"
                    % (tid, why, nums, self._window_str()))

    def _window_str(self):
        c = self.cfg
        if int(c["gate_mode"]) == BGATE.GATE_RADIUS:
            return ("R_obs %.1f..%.1f mm hyst %.1f, vote %d-of-%d drop<%d"
                    % (1000 * c["r_obs_min_m"], 1000 * c["r_obs_max_m"],
                       1000 * c["r_obs_hyst_m"], c["vote_needed"],
                       c["vote_window"], c["vote_drop"]))
        return ("n_hi %.2f n_lo %.2f, vote %d-of-%d drop<%d"
                % (c["n_hi"], c["n_lo"], c["vote_needed"], c["vote_window"],
                   c["vote_drop"]))

    def _publish_metrics(self, tracks, c, source):
        """Per-track numbers for rqt_plot, plus the throttled 1 Hz summary."""
        acc = [t for t in tracks if t.accepted]
        # The scalar topics follow the LOWEST-numbered accepted track, which is
        # the one the servo will have locked; falling back to the lowest track
        # of any state means the plot is not blank while you are tuning it in.
        lead = (sorted(acc, key=lambda t: t.id)[0] if acc else
                (sorted(tracks, key=lambda t: t.id)[0] if tracks else None))
        vals = {"n_tracks": float(len(tracks)),
                "n_accepted": float(len(acc)),
                "n_hi": c["n_hi"], "n_lo": c["n_lo"],
                "r_obs_min_mm": 1000.0 * c["r_obs_min_m"],
                "r_obs_max_mm": 1000.0 * c["r_obs_max_m"]}
        if lead is not None:
            vals.update({
                "n": lead.n if lead.n is not None else float("nan"),
                "r_meas": lead.r if lead.r is not None else float("nan"),
                "r_meas_raw": (lead.r_raw if lead.r_raw is not None
                               else float("nan")),
                "r_exp": lead.r_exp if lead.r_exp is not None else float("nan"),
                "z": lead.z if lead.z is not None else float("nan"),
                "r_obs_mm": (1000.0 * lead.r_obs if lead.r_obs is not None
                             else float("nan")),
                "score": (lead.score if lead.score is not None
                          else float("nan")),
                "accepted": 1.0 if lead.accepted else 0.0})
        for k, pub in self._m.items():
            if k in vals:
                pub.publish(Float64(data=float(vals[k])))

        if self.metrics_pub.get_subscription_count():
            self.metrics_pub.publish(String(data=json.dumps({
                **source,
                "gate_mode": int(c["gate_mode"]),
                "n_hi": c["n_hi"], "n_lo": c["n_lo"],
                "r_obs_min_mm": 1000.0 * c["r_obs_min_m"],
                "r_obs_max_mm": 1000.0 * c["r_obs_max_m"],
                "tracks": [{
                    "id": t.id, "state": t.state,
                    "present": t.blob_idx is not None,
                    "u": round(t.u, 1), "v": round(t.v, 1),
                    "r_meas": round(t.r, 2) if t.r else None,
                    "r_meas_raw": round(t.r_raw, 2) if t.r_raw else None,
                    "r_exp": round(t.r_exp, 2) if t.r_exp else None,
                    "z": round(t.z, 4) if t.z else None,
                    "r_obs_mm": round(1000 * t.r_obs, 2) if t.r_obs else None,
                    "n": round(t.n, 3) if t.n is not None else None,
                    "solidity": round(t.sol, 3) if t.sol else None,
                    "circ": round(t.circ, 3) if t.circ else None,
                    "votes": "%d/%d" % (sum(1 for x in t.votes if x),
                                        len(t.votes)),
                    "hits": t.hits, "misses": t.misses,
                } for t in sorted(tracks, key=lambda k: k.id)]})))

        now = self.get_clock().now().nanoseconds * 1e-9
        period = c["log_summary_period_s"]
        if (now - self._last_summary) >= period:
            self._last_summary = now
            rate = (100.0 * sum(self._accept_hist) / len(self._accept_hist)
                    if self._accept_hist else 0.0)
            self.get_logger().info(
                "detector: %s | frames=%d accept=%.0f%% of last %d"
                % (self.bank.summary(), self._frames, rate,
                   len(self._accept_hist)))

    def _on_info(self, msg):
        was_synth = self.K is not None and not self.K_from_info
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.K_from_info = True
        # Kept so _ensure_K can compare it against the image actually being
        # processed. Nothing did that before, and the failure it allows is
        # silent and exactly 2x -- see the check there.
        self.K_res = (int(msg.width), int(msg.height))
        # camera_info_used is TRANSIENT_LOCAL, so if a synthesised K was
        # already published there it stays the answer for every late subscriber
        # until it is overwritten. Republishing on the upgrade is what stops
        # the servo laws reading stale intrinsics that the detector itself has
        # already stopped using.
        if was_synth:
            self.get_logger().info(
                "real CameraInfo arrived (fx=%.2f cx=%.1f cy=%.1f); replacing "
                "the synthesised intrinsics"
                % (self.K[0, 0], self.K[0, 2], self.K[1, 2]))
        if not self._info_published or was_synth:
            self.info_pub.publish(self._make_info(msg.width, msg.height))
            self._info_published = True

    def _ensure_K(self, width, height):
        """Get intrinsics, falling back to synthesising them from the FOV.

        Under Gazebo Fortress the gz Sensors system does publish camera_info
        and ros_gz_bridge carries it, so this path should not be reached; it
        stays as the safety net for the case where the detector is run against
        a camera that is up before its info publisher is. (Under Gazebo Classic
        it was not a safety net but the primary path -- see
        docs/migration/ROS2_PORT.md M-12.)

        Blocking on CameraInfo instead would hang the whole pipeline waiting
        for something that, with the old plugin, was never coming.

        A pinhole camera's intrinsics follow exactly from the FOV and the
        image size, and this is a SIMULATED camera whose FOV we set ourselves,
        so synthesising them is exact rather than approximate:
            fx = fy = (width/2) / tan(hfov/2),  cx = width/2,  cy = height/2
        VERIFIED against the renderer, not assumed: inverting the simulator's
        own depth cloud (X = (u-cx)*Z/fx) over 165115 pixels gives fx = 348.68
        against 349.23 synthesised, +0.16%. A silent fallback to a default
        60 deg FOV would have read 554.25, i.e. +59%, so the check
        discriminates sharply and the synthesised value passes it.

        A real CameraInfo, if one arrives, still wins - see _on_info - so
        pointing this node at hardware needs no change."""
        if self.K is not None:
            self._check_K_resolution(width, height)
            return self.K

        # Give a real CameraInfo ~info_wait_s to show up first. The deadline is
        # anchored to the first frame rather than to __init__ because under
        # use_sim_time the clock can still be at zero when the node starts.
        # Returning None means "no intrinsics yet" - the caller skips the frame
        # rather than proceeding with K unset.
        now = self.get_clock().now()
        if self._info_deadline is None:
            self._info_deadline = now + Duration(seconds=self.info_wait)
        if now < self._info_deadline:
            self.get_logger().info(
                "waiting up to %.1f s for CameraInfo on %s before synthesising "
                "intrinsics" % (self.info_wait,
                                self.resolve_topic_name("~/camera_info")),
                throttle_duration_sec=5.0)
            return None

        fx = (width / 2.0) / math.tan(self.hfov / 2.0)
        self.K = np.array([[fx, 0.0, width / 2.0],
                           [0.0, fx, height / 2.0],
                           [0.0, 0.0, 1.0]])
        self.get_logger().warn(
            "no CameraInfo on %s yet; synthesised intrinsics from hfov=%.4f "
            "rad and %dx%d: fx=fy=%.2f cx=%.1f cy=%.1f (exact for this pinhole "
            "sim camera, and superseded automatically if real intrinsics "
            "arrive)" % (self.resolve_topic_name("~/camera_info"), self.hfov,
                         width, height, fx, width / 2.0, height / 2.0))
        self.info_pub.publish(self._make_info(width, height))
        self._info_published = True
        return self.K

    def _check_K_resolution(self, width, height):
        """Refuse to keep quiet about intrinsics from a different resolution.

        fx SCALES WITH IMAGE WIDTH. A CameraInfo describing 1280x720 applied to
        a 640x360 image doubles fx, and every range this node derives from
        Z = fx*R/r_px is then exactly 2x too far -- with no error anywhere,
        because each number is individually well-formed. Blob radii stay
        plausible, the reprojection stays self-consistent, and only a SECOND,
        independent range estimate can see it.

        That is not hypothetical here: this rig runs stereo and radius branches
        side by side precisely so they can disagree, and a 2x disagreement
        between them was the symptom that sent someone looking for this check.
        (It turned out to be the fruit-size prior that time -- MEASURED
        640x360/fx=350.107 on every topic, consistent -- but nothing was
        watching this, and the next one may not be so lucky.)

        Logged once per distinct mismatch, not throttled: it is a
        misconfiguration, not a transient, and it must not scroll away.
        """
        res = getattr(self, "K_res", None)
        if res is None or (width, height) == res:
            return
        if getattr(self, "_K_res_warned", None) == (res, width, height):
            return
        self._K_res_warned = (res, width, height)
        sx = float(width) / max(res[0], 1)
        self.get_logger().error(
            "CameraInfo RESOLUTION MISMATCH: intrinsics describe %dx%d but the "
            "image being processed is %dx%d (scale %.3f). fx=%.2f is therefore "
            "wrong by that factor and EVERY range from Z=fx*R/r_px is scaled by "
            "1/%.3f. Fix the camera_info source; do not rescale here, because a "
            "silently corrected fx is indistinguishable from a correct one."
            % (res[0], res[1], width, height, sx, self.K[0, 0], sx))

    def _make_info(self, width, height):
        ci = CameraInfo()
        ci.width, ci.height = width, height
        ci.distortion_model = "plumb_bob"
        ci.d = [0.0] * 5
        ci.k = list(self.K.flatten())
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        ci.p = [self.K[0, 0], 0.0, self.K[0, 2], 0.0,
                0.0, self.K[1, 1], self.K[1, 2], 0.0,
                0.0, 0.0, 1.0, 0.0]
        return ci

    def _on_depth(self, msg):
        # 32FC1 metres (simulation) or 16UC1 millimetres (the Orbbec driver),
        # readiness T4.4; anything else is refused with the reason.
        z, why = DEPTH.decode_msg(msg)
        if z is None:
            self.get_logger().warn("depth refused: %s" % why, throttle_duration_sec=10.0)
            return
        # Append rather than replace: _on_image looks the right frame up by
        # stamp, so a frame must stay reachable for a few cycles after it
        # arrives. One tuple, so stamp and array can never be mismatched.
        self.depth_buf.append((msg.header.stamp, z))

    def _deproject(self, u, v, z):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])

    def _depth_for(self, stamp):
        """The depth frame belonging to THIS image, chosen by stamp.

        Not "the most recent depth frame", which is what this used to use and
        is wrong about half the time. RGB and depth come from one render and
        carry IDENTICAL stamps (measured: 72 of 72 matched), but they arrive on
        independent callbacks about 8 ms apart - and label_blobs can be a pure
        Python row loop, so the detector routinely spends longer in one image
        than the 0.167 s between frames. Whichever way the race falls, "latest"
        is then a frame the arm has already moved past, and the blob's own
        pixels index onto the BACKGROUND behind the fruit. MEASURED before this
        fix: the skew was 0.167 s - exactly one frame - on 105 of 217 blobs,
        and every one of those lost its depth.

        Looking the frame up by stamp removes the race entirely rather than
        tolerating it: the matching frame is still in the buffer whichever
        callback ran first."""
        buf = list(self.depth_buf)          # snapshot; _on_depth appends live
        if not buf:
            self._z_fail["no_depth_yet"] += 1
            return None
        t = _secs(stamp)
        best = min(buf, key=lambda e: abs(_secs(e[0]) - t))
        skew = abs(_secs(best[0]) - t)
        if skew <= 1e-6:
            self._pair_exact += 1
        elif skew <= self.depth_max_skew:
            self._pair_skewed += 1
            self._pair_skews.append(skew)
        if skew > self.depth_max_skew:
            self._z_fail["stamp_skew"] += 1
            self.get_logger().warn(
                "no depth frame within %.3f s of the image (nearest %.3f s, "
                "%d buffered); treating depth as unavailable"
                % (self.depth_max_skew, skew, len(buf)),
                throttle_duration_sec=5.0)
            return None
        return (best[1], best[0])

    def _report_z_fail(self):
        if self._z_fail:
            self.get_logger().info(
                "depth unavailable, by cause: %s"
                % ", ".join("%s=%d" % kv for kv in sorted(self._z_fail.items())))
            self._z_fail.clear()

        # THE COST OF depth_max_skew_s, MEASURED, not assumed. Under Classic
        # every pairing was exact; under Fortress a share of them come from the
        # adjacent render. A run whose results are quoted should say which.
        total = self._pair_exact + self._pair_skewed
        if total:
            med = (sorted(self._pair_skews)[len(self._pair_skews) // 2]
                   if self._pair_skews else 0.0)
            worst = max(self._pair_skews) if self._pair_skews else 0.0
            self.get_logger().info(
                "depth pairing: %d exact + %d skewed of %d (%.0f%% exact), "
                "skew median %.3f s worst %.3f s, tolerance %.3f s"
                % (self._pair_exact, self._pair_skewed, total,
                   100.0 * self._pair_exact / total, med, worst,
                   self.depth_max_skew))
            self._pair_exact = self._pair_skewed = 0
            self._pair_skews = []

        metrics = self._tf_metrics()
        if metrics["images_received"]:
            self.get_logger().info("TF/perception totals: " + json.dumps(metrics, sort_keys=True))

    def _depth_at(self, us, vs, stamp=None, frame=None):
        """Depth of the NEAREST coherent surface inside the blob.

        The rim pixels of a sphere straddle the silhouette, so half of them
        read the BACKGROUND - metres further away. Restricting to the inner
        core removes most of that.

        The core is not enough on its own. A median over it is still background
        as soon as background is more than half the samples, and that is not a
        corner case: MEASURED on this rig, blobs whose fruit sat at ~0.24 m
        returned 1.417 m and 0.618 m, which collapsed r_exp, sent n to 17, and
        got the fruit dropped as an unsplittable cluster. So the estimate is
        now the nearest well-supported surface rather than the middle one -
        background is always BEHIND the fruit, never in front, and
        blob_geom.nearest_surface_depth uses exactly that asymmetry.

        Two guards come first, because no depth is better than wrong depth:
        a stale depth frame, and too few valid samples to conclude anything."""
        if frame is None:
            frame = self._depth_for(stamp) if stamp is not None else None
        if frame is None:
            return None
        depth, depth_stamp = frame
        # STALE DEPTH IS WORSE THAN NO DEPTH, and the staleness used to be
        # MANUFACTURED here by reading the newest buffer entry lazily at this
        # point, after the caller had already spent a frame interval in
        # label_blobs. _on_image now snapshots one (array, stamp) pair and
        # passes it down, so a frame is measured against the depth that was
        # current when it started.
        if stamp is not None and depth_stamp is not None:
            skew = abs(_secs(stamp) - _secs(depth_stamp))
            if skew > self.depth_max_skew:
                self.get_logger().warn(
                    "depth frame is %.3f s from the image (max %.3f s); "
                    "treating depth as unavailable"
                    % (skew, self.depth_max_skew),
                    throttle_duration_sec=5.0)
                return None
        h, w = depth.shape
        ok = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
        us, vs = us[ok], vs[ok]
        if us.size == 0:
            self._z_fail["off_image"] += 1
            return None
        cu, cv = us.mean(), vs.mean()
        r = max(1.0, 0.6 * math.sqrt(us.size / math.pi))
        core = ((us - cu) ** 2 + (vs - cv) ** 2) <= r * r
        # A ragged blob can put its own centroid outside itself, leaving almost
        # nothing within 0.6r of it. Falling back at <5 rather than <3 because
        # 5 is what the estimator below needs; the old <3 could hand it a
        # 3-pixel core it could only reject.
        if core.sum() < 5:
            core = np.ones_like(us, dtype=bool)
        d = depth[vs[core], us[core]]
        d = d[np.isfinite(d) & (d > self.depth_min) & (d < self.depth_max)]
        if d.size < 5:
            # Fewer than this and "nearest well-supported surface" has no
            # meaning - any answer would be one speckle's opinion.
            self._z_fail["no_valid_px"] += 1
            return None
        z = G.nearest_surface_depth(d, self.depth_spread,
                                    min_frac=self.cfg["depth_min_frac"],
                                    min_count=int(self.cfg["depth_min_count"]))
        if z is None:
            self._z_fail["no_supported_surface"] += 1
        return z

    # -------------------------------------------------------------- mask work
    def _tf_at_stamp(self, header):
        """Exact image-stamp lookup, zero timeout; unavailable means defer."""
        try:
            tfm = self.tf_buf.lookup_transform(self.base_frame, header.frame_id,
                                                Time.from_msg(header.stamp))
            return _mat_from_tf(tfm)
        except Exception:
            return None

    def _latest_tf(self, header):
        try:
            tfm = self.tf_buf.lookup_transform(self.base_frame, header.frame_id, Time())
            return _mat_from_tf(tfm), _secs(tfm.header.stamp)
        except Exception:
            return None

    @staticmethod
    def _distribution(values):
        if not values:
            return None
        return dict(zip(("min", "median", "p95", "max"),
                        map(float, np.percentile(values, [0, 50, 95, 100]))))

    def _tf_metrics(self):
        metrics = self._pending.metrics()
        wall = time.monotonic() - self._processing_wall_start
        now = self.get_clock().now().nanoseconds * 1e-9
        sim = 0 if self._processing_ros_start is None else now - self._processing_ros_start
        # TF resolution also runs during CameraInfo/config warm-up. Only
        # frames that reached detector output count towards detector rate.
        processed = self._frames
        metrics.update(
            image_minus_newest_tf_s=self._distribution(self._tf_lags),
            processing_wall_s=self._distribution(self._processing_durations),
            image_callback_wall_s=self._distribution(self._image_callback_durations),
            detector_hz_wall=processed / wall if wall > 0 else None,
            detector_hz_ros=processed / sim if sim > 0 else None,
            image_hz_wall=metrics["images_received"] / wall if wall > 0 else None,
            tf_resolution=self._tf_mode, **self._detector_stats)
        return metrics

    def _on_image(self, msg):
        """Queue by source stamp and return. TF/depth callbacks remain runnable."""
        start = time.monotonic()
        if self._processing_ros_start is None:
            self._processing_ros_start = self.get_clock().now().nanoseconds * 1e-9
            self._processing_wall_start = start
        self._pending.add(msg, _secs(msg.header.stamp), start)
        newest = self._latest_tf(msg.header)  # zero-time lookup for arrival-lag metrics
        if newest is not None:
            self._tf_lags.append(_secs(msg.header.stamp) - newest[1])
        self._image_callback_durations.append(time.monotonic() - start)

    def _process_pending(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        result = self._pending.poll(now, time.monotonic(),
            exact=lambda msg: self._tf_at_stamp(msg.header),
            latest=lambda msg: self._latest_tf(msg.header))
        if result is None:
            return
        pending, matrix, self._tf_mode, self._frame_tf_stamp = result
        if self._tf_mode != "exact":
            self.get_logger().warn(
                "TF deferred frame %s: image=%.6f TF=%s age=%.3f sim s "
                "queued=%.3f wall s; latest skew limit=%.3f s"
                % (self._tf_mode, pending.stamp, self._frame_tf_stamp,
                   now - pending.stamp, time.monotonic() - pending.received_wall,
                   self._pending.latest_max_skew), throttle_duration_sec=5.0)
        start = time.monotonic()
        self._process_image(pending.message, matrix)
        done = time.monotonic()
        self._processing_durations.append(done - start)
        # readiness T5.2: wall times for the end-to-end latency, keyed by the
        # frame's acquisition stamp (realtime clock: comparable across nodes)
        rt = time.time()
        st = pending.message.header.stamp
        self.pub_timing.publish(String(data=json.dumps(dict(
            stamp_ns=st.sec * 1_000_000_000 + st.nanosec,
            t_recv=rt - (done - pending.received_wall), t_start=rt - (done - start),
            t_done=rt))))

    def _morph(self, mask, c):
        """Close speckle, optionally open, optionally re-fill contours solid.

        THIS STAGE DID NOT EXIST. A specular highlight on a glossy fruit fails
        the saturation test, punching a hole in the middle of the blob. The
        area-equivalent radius sqrt(A/pi) then reports a fruit that is smaller
        than it is, and because n = (r/r_exp)^2 the error is squared on its way
        into the gate. That is a large part of the r_meas swing in the report
        (12.7 -> 20.0 px), and it also explains circularity as low as 0.53 on
        a perfectly round object -- a holed, ragged mask has a long perimeter.

        No-op without cv2, which is guarded rather than required: the detector
        must still run (degraded, and saying so) on a machine without it.
        """
        if not HAVE_CV2:
            return mask
        if c["morph_close_px"] <= 0 and c["morph_open_px"] <= 0 \
                and not c["fill_holes"]:
            return mask
        m = mask.astype(np.uint8)
        if c["morph_open_px"] > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (c["morph_open_px"], c["morph_open_px"]))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        if c["morph_close_px"] > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (c["morph_close_px"], c["morph_close_px"]))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        if c["fill_holes"]:
            # RETR_EXTERNAL keeps only outer boundaries; redrawing them filled
            # removes every interior hole in one pass, whatever its shape.
            cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cont:
                cv2.drawContours(m, cont, -1, 1, -1)
        return m.astype(bool)

    def _radius_px(self, npx, us, vs, method):
        """Apparent radius, by the selected method.

        0 sqrt(area/pi)        legacy. Cheapest, but it is an AREA measure, so
                               every pixel the mask loses to occlusion, shadow
                               or a highlight shrinks it directly.
        1 minEnclosingCircle   fits the outer boundary, so interior damage and
                               a ragged edge cost far less. The brief's
                               preferred method, and the default.
        2 median contour dist  median |p - centroid| over the boundary, scaled
                               to a circle's mean radius. Most robust to a
                               partially occluded limb, least robust to a
                               genuinely non-circular blob.
        """
        area_r = math.sqrt(npx / math.pi)
        if method == 0 or not HAVE_CV2 or len(us) < 5:
            return area_r
        pts = np.stack([np.asarray(us), np.asarray(vs)], axis=1).astype(np.int32)
        try:
            if method == 1:
                _c, r = cv2.minEnclosingCircle(pts)
                # An enclosing circle is an upper bound and runs ~3-6% high on
                # a clean disc; scale it back onto the same footing as the
                # area radius so radius_method can be switched live without
                # every downstream threshold moving.
                return float(r) * 0.955
            cu, cv_ = float(np.mean(us)), float(np.mean(vs))
            d = np.hypot(np.asarray(us) - cu, np.asarray(vs) - cv_)
            # For a filled disc the median distance from centre is r/sqrt(2).
            return float(np.median(d)) * math.sqrt(2.0)
        except Exception:                               # noqa: BLE001
            return area_r

    def _process_image(self, msg, T):
        # None means the CameraInfo grace period is still open. Skip the frame:
        # every projection below needs K, and at 6 Hz the cost of waiting is a
        # few dropped frames during startup, before the servo laws have begun.
        if self._ensure_K(msg.width, msg.height) is None:
            return
        # ONE bind of the live config for this whole frame. See _on_param_set's
        # note on atomicity: rebinding a reference is safe, reading fifteen
        # attributes that the parameter callback is midway through changing is
        # not.
        c = self.cfg
        if c is None:
            return
        if msg.encoding not in ("rgb8", "bgr8"):
            self.get_logger().warn("unexpected encoding %s" % msg.encoding,
                                   throttle_duration_sec=10.0)
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            img = img[..., ::-1]

        h, s, v = hsv_from_rgb(img)
        # TWO explicit hue bands OR-ed together. The old single test
        # `(h <= h_lo) | (h >= h_hi)` is the special case h1=[0,h_lo],
        # h2=[h_hi,179], and it could not express "widen only the upper end".
        band1 = (h >= c["h1_lo"]) & (h <= c["h1_hi"])
        band2 = (h >= c["h2_lo"]) & (h <= c["h2_hi"])
        mask = ((band1 | band2) & (s >= c["s_lo"]) &
                (v >= c["v_lo"]) & (v <= c["v_hi"]))
        mask = self._morph(mask, c)

        out = PotatoDetectionArray()
        out.header = msg.header

        # T was resolved non-blockingly for this image before processing.

        # ==================== SIZE-AWARE GATING ====================
        # Every blob is measured against what ONE fruit would look like at its
        # own range, not against a fixed pixel budget. See blob_geom.py.
        fx = float(self.K[0, 0])
        fruit_r = self.fruit_d / 2.0
        # ONE depth frame for this whole image, chosen by stamp and resolved
        # once up front. Doing it per blob would let _on_depth swap the buffer
        # mid-loop and give two blobs in the same image different depths.
        dframe = self._depth_for(msg.header.stamp)
        parts = []          # (npx, us, vs) that survived SPLITTING
        self.diag = []      # per-blob diagnostics, for the debug overlay
        candidate_count = cluster_count = 0
        # ---------------------------------------------------------------
        # PASS 1: SPLITTING ONLY.
        #
        # This loop used to decide ACCEPT / REJECT_SMALL as well, per frame,
        # from a single instantaneous measurement -- which is precisely how
        # the same fruit came to flip verdicts between consecutive frames.
        # Accept/reject now belongs to GateBank (pass 2), which sees the whole
        # history of a track. All this loop still does is ask "is this blob
        # more than one fruit, and can I cut it?", which IS a per-frame
        # question about this frame's pixels.
        # ---------------------------------------------------------------
        for bi, (npx, us, vs) in enumerate(label_blobs(mask, self.min_px)):
            candidate_count += 1
            # SURFACE -> CENTRE, before r_exp. _depth_at measures the fruit's
            # near FACE (deliberately - the 3D path below applies its own
            # correction and would otherwise double-count), but r_exp = fx*R/Z
            # is the projection of a sphere at CENTRE distance. Using the face
            # inflates r_exp by Z/(Z-R) and so deflates n by its square: at
            # 0.20 m that is a 19% under-read, and MEASURED before this
            # correction a lone fruit peaked at n=0.90 instead of 1.0. The
            # thresholds are specified against n=1 per fruit, so the bias has
            # to come out here rather than be absorbed into them.
            z_face = self._depth_at(us, vs, msg.header.stamp, dframe)
            z = None if z_face is None else z_face + fruit_r
            r_exp = G.expected_radius_px(fx, fruit_r, z)
            n = G.fruit_count(npx, r_exp)
            sol = G.solidity(npx, G.convex_hull_area(us, vs))
            circ = G.circularity(npx, G.mask_perimeter(us, vs, mask.shape))
            shape_multi = ((sol is not None and sol < c["solidity_min"]) or
                           (circ is not None and circ < c["circularity_min"]))
            # CLUSTER is now the ONLY per-frame verdict. REJECT_SMALL is gone
            # from this loop: a small blob is simply passed on to the bank,
            # which decides over several frames whether it is a small fruit or
            # a fragment. Dropping it here is what made a legitimately small
            # fruit -- three of the eighteen in this scene -- undetectable.
            verdict = (G.CLUSTER
                       if (n is not None and n > c["n_cluster"] and shape_multi)
                       else G.ACCEPT)
            # Measured AND expected, always - a verdict without the numbers
            # behind it cannot be argued with from a log file. DEBUG now, not
            # INFO: at 6 Hz with three blobs this was 18 lines a second.
            facts = ("blob id=%d: n=%s solidity=%s circ=%s Z=%s r_exp=%s "
                     "r_meas=%.1f" % (
                         bi, _f(n), _f(sol), _f(circ), _f(z, "%.3f"),
                         _f(r_exp, "%.1f"), math.sqrt(npx / math.pi)))
            self.get_logger().debug(facts)

            if verdict == G.CLUSTER:
                cluster_count += 1
                self._detector_stats["cluster_split_attempts"] += 1
                pieces = split_blob(us, vs, r_exp, mask.shape)
                if pieces:
                    self._detector_stats["cluster_split_successes"] += 1
                    self._say(bi, verdict + str(len(pieces)),
                              "%s -> CLUSTER, split into %d", facts,
                              len(pieces), debug=True)
                    parts.extend(pieces)
                elif n is None:
                    # NO DEPTH, SO NO EVIDENCE OF EXCESS AREA. Shape alone
                    # called this a cluster and the split found nothing to cut,
                    # which means the two disagree - and a blob may only be
                    # thrown away on positive evidence that it is more than one
                    # fruit. n IS that evidence and it is unavailable here.
                    # Keeping it costs at worst one slightly-too-large blob;
                    # dropping it costs the servo its target, which is the
                    # failure this whole gate exists to stop. IBVS needs only
                    # the pixels, and it still gets them.
                    self._say(bi, "KEEP_NO_Z",
                              "%s -> ragged but NO DEPTH, so no evidence of "
                              "excess area; split found nothing to cut; KEPT "
                              "WHOLE", facts, debug=True)
                    parts.append((npx, us, vs))
                else:
                    self._detector_stats["cluster_split_failures"] += 1
                    # Unresolved clusters never become grasp candidates.
                    self._say(bi, "DROP",
                              "%s -> CLUSTER but BOTH Hough and watershed "
                              "failed to split it%s; DROPPED", facts,
                              "" if HAVE_CV2 else " (cv2 unavailable)",
                              warn=True)
                continue

            parts.append((npx, us, vs))

        # ---------------------------------------------------------------
        # PASS 2: MEASURE, THEN LET THE BANK DECIDE.
        #
        # Each surviving part is measured once, with the configured radius
        # method, and handed to GateBank. The bank owns association, EMA/median
        # smoothing, the Schmitt trigger and the N-of-M vote -- everything that
        # needs history rather than a single frame.
        # ---------------------------------------------------------------
        raw = []
        for npx, us, vs in parts:
            r_meas = self._radius_px(npx, us, vs, int(c["radius_method"]))
            z_face = self._depth_at(us, vs, msg.header.stamp, dframe)
            z = z_face
            if z_face is not None and c["depth_is_surface"]:
                # Surface -> centre WITHOUT using the size prior: one
                # fixed-point step from the blob's own apparent radius. The
                # residual error is O(R^2/Z), about 1 mm here, and unlike
                # `z_face + fruit_r` it stays correct for a fruit that is not
                # the believed size -- which, in this scene, most are not.
                z = z_face + (r_meas * z_face / fx)
            # Circular mean hue (red wraps 179 -> 0): the re-association
            # colour gate (ego_motion).
            ang = h[vs, us].astype(float) * (math.pi / 90.0)
            hue = (math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
                   * (90.0 / math.pi)) % 180.0
            raw.append({"u": float(np.mean(us)), "v": float(np.mean(vs)),
                        "r_meas": float(r_meas), "z": z, "hue": hue,
                        "solidity": G.solidity(npx, G.convex_hull_area(us, vs)),
                        "circ": G.circularity(
                            npx, G.mask_perimeter(us, vs, mask.shape))})

        # The camera pose at THIS image (T: optical frame -> base, from the
        # exact-stamp TF), so the bank can follow the fruit through arm motion.
        cam = None
        if T is not None:
            cam = {"T": T, "K": (float(self.K[0, 0]), float(self.K[1, 1]),
                                 float(self.K[0, 2]), float(self.K[1, 2])),
                   "size": (msg.width, msg.height)}
        events, tracks = self.bank.step(raw, fx, fruit_r, cam=cam,
                                        stamp=_secs(msg.header.stamp))
        self._log_events(events)

        # Diagnostics for the overlay, keyed by the part each track consumed.
        for t in tracks:
            if t.blob_idx is None or t.blob_idx >= len(parts):
                continue
            _npx, us, vs = parts[t.blob_idx]
            self.diag.append((us, vs, t.n, t.r_exp, t.z,
                              "ACCEPT" if t.accepted else "REJECT", t))

        # Only ACCEPTED tracks become detections. A coasting track publishes
        # nothing this frame -- it has no pixels to report -- but it keeps its
        # ID and its state, so the servo's own tracker sees a gap, not a new
        # object. That is the difference between "occluded" and "gone".
        emit = [(t, parts[t.blob_idx]) for t in tracks
                if t.accepted and t.blob_idx is not None
                and t.blob_idx < len(parts)]
        self._accept_hist.append(1.0 if emit else 0.0)
        self._frames += 1

        for t, (npx, us, vs) in emit:
            det = PotatoDetection()
            det.header = msg.header
            det.class_id = 0
            det.class_name = "tomato"
            det.u_min, det.u_max = float(us.min()), float(us.max())
            det.v_min, det.v_max = float(vs.min()), float(vs.max())
            det.u_center = float(us.mean())
            det.v_center = float(vs.mean())
            # THE SMOOTHED radius, not this frame's raw one. Downstream
            # (long_axis_m below, and the servo's range estimate) inherits
            # whatever noise is left here, and n = (r/r_exp)^2 squares it, so
            # this substitution is the single highest-leverage line in the
            # change. Falls back to the area radius only if the track somehow
            # has no smoothed value yet.
            r_px = float(t.r) if t.r is not None else math.sqrt(npx / math.pi)
            # Confidence is the vote fraction: how many of the last M frames
            # this track passed the gate. That is a real, monotone measure of
            # how sure we are, unlike the old area ratio against a hardcoded
            # 12 px.
            det.confidence = float(t.pass_frac())

            # Same stamp guard as the gating pass: this z becomes PBVS's 3D
            # point, so a skewed frame here puts the fruit somewhere it is not.
            z = self._depth_at(us, vs, msg.header.stamp, dframe)
            if z is not None and T is not None:
                p_cam = self._deproject(det.u_center, det.v_center, z)
                # SURFACE -> CENTRE. A depth camera measures the FRONT of the
                # fruit, but a gripper has to be closed around its CENTRE. On a
                # 40 mm tomato that is a 20 mm error - half a radius of the
                # jaw's whole travel - and it biases every grasp toward closing
                # on the near edge, where the pads skid off. Measured before
                # this correction: fruit truly at x = 0.280 reported at 0.265,
                # i.e. 0.015 m short, which is the radius less the small amount
                # the blob's median depth already sits inside the silhouette.
                # Push the point along the viewing ray, away from the camera.
                #
                # The NOMINAL radius is used rather than the one measured from
                # the blob: the measured size is itself biased small (the dim
                # rim pixels fall below the saturation threshold, giving 0.034 m
                # for a 0.040 m fruit), so using it would under-correct.
                n = np.linalg.norm(p_cam)
                if n > 1e-6:
                    p_cam = p_cam + (self.fruit_d / 2.0) * (p_cam / n)
                p_base = T[:3, :3] @ p_cam + T[:3, 3]
                det.table_frame_valid = True
                det.table_x_m, det.table_y_m, det.table_z_m = (
                    float(p_base[0]), float(p_base[1]), float(p_base[2]))
                # Metric size straight off the apparent radius at known depth.
                d_m = 2.0 * r_px * z / self.K[0, 0]
                det.long_axis_m = det.short_axis_m = float(d_m)
            else:
                # Depth is gone (fruit inside the stereo floor, or TF late).
                # The detection is still published: IBVS only needs the pixels,
                # and it is IMPORTANT that it keeps getting them here, because
                # continuing to servo after depth dies is precisely the
                # difference this experiment is set up to measure.
                det.table_frame_valid = False
                det.long_axis_m = det.short_axis_m = float(
                    2.0 * r_px * self.fruit_d)   # unscaled placeholder
            det.axis_angle_deg = 0.0
            det.axis_angle_measured = False      # a sphere has no long axis
            out.detections.append(det)

        self.pub.publish(out)
        # One source-stamped envelope on the EXISTING diagnostics topic. IDs
        # align exactly with the PotatoDetectionArray order, without changing
        # its shared IBVS/PBVS contract or introducing a custom message.
        self._publish_metrics(tracks, c, {
            "schema_version": 1,
            "performance": self._tf_metrics(),
            "stamp": _secs(msg.header.stamp),
            "stamp_ns": int(msg.header.stamp.sec) * 1000000000 + int(msg.header.stamp.nanosec),
            "frame_id": msg.header.frame_id,
            "base_frame": self.base_frame,
            "depth_stamp": _secs(dframe[1]) if dframe is not None else None,
            "tf_stamp": self._frame_tf_stamp,
            "n_tracks": len(tracks), "n_accepted": len(emit),
            "n_candidates": candidate_count, "n_clusters": cluster_count,
            "detection_track_ids": [t.id for t, _ in emit],
        })

        self._publish_debug(msg, img, mask, c)

    # ---------------------------------------------------------------- overlay
    def _publish_debug(self, msg, img, mask, c):
        """Mask and annotated overlay -- both OPT-IN and RATE-LIMITED.

        The detector already costs ~0.8 of a core and drops frames under load
        (docs/harvest/00_audit.md 0.2), so a debug composite on the hot path
        would take the perception budget it is meant to help you measure.
        Nothing here runs unless something is actually subscribed, and the
        annotated view is additionally capped at debug_image_rate_hz.
        """
        if self.mask_pub.get_subscription_count():
            mm = Image()
            mm.header = msg.header
            mm.height, mm.width = msg.height, msg.width
            mm.encoding = "mono8"
            mm.step = msg.width
            mm.data = (mask.astype(np.uint8) * 255).tobytes()
            self.mask_pub.publish(mm)

        if not (c["publish_debug_image"] and self.dbg.get_subscription_count()):
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        rate = max(0.1, c["debug_image_rate_hz"])
        if self._last_dbg is not None and (now - self._last_dbg) < 1.0 / rate:
            return
        self._last_dbg = now

        vis = img.copy()
        vis[mask] = np.array([255, 255, 0], dtype=np.uint8)
        if HAVE_CV2:
            colour = {"ACCEPT": (0, 255, 0), "REJECT": (255, 0, 0)}
            for us_b, vs_b, n, r_exp, z, verdict, t in self.diag:
                col = colour.get(verdict, (255, 160, 0))
                u0, v0 = int(us_b.min()), int(vs_b.min())
                u1, v1 = int(us_b.max()), int(vs_b.max())
                cv2.rectangle(vis, (u0, v0), (u1, v1), col, 2 if t.accepted
                              else 1)
                if r_exp:
                    cv2.circle(vis, ((u0 + u1) // 2, (v0 + v1) // 2),
                               int(round(r_exp)), (0, 200, 255), 1)
                if t.r:
                    cv2.circle(vis, ((u0 + u1) // 2, (v0 + v1) // 2),
                               int(round(t.r)), col, 1)
                lines = (
                    "T%d %s %d/%d" % (t.id, verdict,
                                      sum(1 for x in t.votes if x),
                                      len(t.votes)),
                    "R=%s mm" % (("%.1f" % (1000 * t.r_obs)) if t.r_obs
                                 else "n/a"),
                    "r=%.1f exp=%s" % (t.r or -1.0, _f(r_exp, "%.0f")),
                    "n=%s Z=%s" % (_f(n), _f(z, "%.3f")),
                    "sol=%s circ=%s" % (_f(t.sol), _f(t.circ)),
                )
                for k, txt in enumerate(lines):
                    cv2.putText(vis, txt, (u0, max(9, v0 - 2 - 10 * k)),
                                cv2.FONT_HERSHEY_PLAIN, 0.7, col, 1,
                                cv2.LINE_AA)
            hdr = ("mode=%s  %s  tracks=%d acc=%d"
                   % ("RADIUS" if c["gate_mode"] else "N",
                      self._window_str(), len(self.bank.tracks),
                      len(self.bank.accepted_tracks())))
            cv2.putText(vis, hdr, (4, 12), cv2.FONT_HERSHEY_PLAIN, 0.8,
                        (255, 255, 255), 1, cv2.LINE_AA)

        m = Image()
        m.header = msg.header
        m.height, m.width = msg.height, msg.width
        m.encoding = "rgb8"
        m.step = msg.width * 3
        m.data = vis.tobytes()
        self.dbg.publish(m)


def _mat_from_tf(tfm):
    t = tfm.transform.translation
    q = tfm.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [t.x, t.y, t.z]
    return M


def main(args=None):
    RT.init(args)
    node = TomatoDetector()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
