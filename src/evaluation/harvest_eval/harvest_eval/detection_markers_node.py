#!/usr/bin/env python3
"""Turn PotatoDetectionArray into RViz markers, so the detector's output can be
seen in the SAME 3D scene as the arm rather than only as a 2D mask image.

WHY THIS IS A SEPARATE NODE. tomato_detector deliberately imports neither cv2
nor tf-heavy machinery beyond one lookup, and it runs in the servo loop's
critical path at 6 Hz. Visualisation is pure overhead to it, so it lives here
and can be switched off (or crash) without touching perception.

TWO KINDS OF DETECTION GET TWO KINDS OF MARKER, because the difference is the
whole point of this rig:

  table_frame_valid = true    stereo depth survived. The fruit is drawn as a
                              solid sphere AT ITS MEASURED 3D POSITION, which
                              is what PBVS servos on.
  table_frame_valid = false   no usable depth: inside the camera's stereo
                              floor, outside its range, or a matching gap.
                              PBVS is blind here; IBVS is not,
                              because it takes range from the apparent radius.
                              The sphere is drawn at the range that radius
                              implies, in a different colour, so you can watch
                              stereo drop out during an approach while the
                              image-based estimate carries on.

The second case is reconstructed here rather than read off the message because
the message has nowhere to carry it -- table_x/y/z are explicitly invalid. It
is the same arithmetic ibvs_node does (Z = fx*R/r), evaluated through the
detector's own republished intrinsics and TF, so what you see is what the
controller sees.

PHASE 8: PICK-AND-PLACE FSM VISUALIZATION
------------------------------------------
Also visualizes FSM state, search sweep progress, pick queue, and IBVS/PBVS
switch point for debugging the pick-and-place pipeline.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-32)
----------------------------------------------------
* `CameraInfo.K` -> `.k`, lower case. This is the single most common silent
  breakage in the port: `msg.K` on a ROS 2 CameraInfo raises AttributeError at
  the first frame, which in a callback is swallowed -- the node stays alive and
  simply never draws anything.
* `rospy.Duration` -> `builtin_interfaces/Duration` on Marker.lifetime.
* `Marker.DELETEALL` is unchanged and still comes first; see the comment.
* THE FRUIT RADIUS IS NO LONGER ONE NUMBER, and on the biological plant it
  never was. `fruit_radius_m` is the fallback used when a detection has no
  valid depth to give a real diameter -- the scaffold's 18 anchors carry radii
  from 11 mm to 19 mm (config/fruit_anchors.yaml), so a single believed radius
  puts a proportional error into the reconstructed range for every fruit that
  is not nominal. That error is REAL and is the controller's, not an artefact
  of this node: ibvs_node makes exactly the same assumption. Drawing it here
  is the point -- the wireframe estimate visibly disagreeing with the fruit is
  what the assumption costs, made visible.
"""
import json
import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
import tf2_ros
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Point, PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from potato_arm_msgs.msg import PotatoDetectionArray


def _rgba(r, g, b, a):
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


RIPE = _rgba(0.90, 0.13, 0.10, 0.95)      # measured 3D position
NODEPTH = _rgba(1.00, 0.75, 0.10, 0.55)   # range from apparent radius
GOAL = _rgba(0.15, 0.85, 0.95, 0.90)      # the servo's pre-grasp goal
TARGET = _rgba(0.20, 1.00, 0.30, 0.95)    # the fruit being grasped
LABEL = _rgba(1.00, 1.00, 1.00, 0.95)

# FSM state colors (Phase 8)
FSM_HOME = _rgba(0.50, 0.50, 1.00, 0.80)        # blue - home/desingularize
FSM_SEARCH = _rgba(1.00, 0.65, 0.00, 0.80)      # orange - blob search
FSM_RANK = _rgba(0.60, 0.20, 0.80, 0.80)        # purple - candidate ranking
FSM_PBVS = _rgba(0.00, 0.80, 0.40, 0.80)        # teal - PBVS coarse approach
FSM_IBVS = _rgba(0.00, 0.40, 1.00, 0.80)        # blue - IBVS fine approach
FSM_GRASP = _rgba(1.00, 0.00, 0.50, 0.80)       # magenta - grasp
FSM_DETACH = _rgba(1.00, 0.40, 0.00, 0.80)      # red-orange - detach
FSM_PLACE = _rgba(0.20, 0.80, 0.20, 0.80)       # green - place
FSM_RETURN = _rgba(0.40, 0.40, 0.40, 0.80)      # gray - return intermediate
FSM_RECOVER = _rgba(1.00, 0.00, 0.00, 0.90)     # red - recovery

FSM_STATE_COLORS = {
    "home_desingularize": FSM_HOME,
    "verify_nonsingular": FSM_HOME,
    "blob_search": FSM_SEARCH,
    "search_sweep": FSM_SEARCH,
    "candidate_ranking": FSM_RANK,
    "coarse_approach": FSM_PBVS,
    "fine_approach": FSM_IBVS,
    "grasp": FSM_GRASP,
    "detach": FSM_DETACH,
    "verify_grasp": FSM_GRASP,
    "query_bucket": FSM_PLACE,
    "place_approach": FSM_PLACE,
    "place_release": FSM_PLACE,
    "return_intermediate": FSM_RETURN,
    "recover": FSM_RECOVER,
}


class DetectionMarkers(Node):

    def __init__(self):
        super().__init__("detection_markers")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("fruit_radius_m", 0.020)
        # Markers are republished every frame, so a lifetime just longer than
        # one detector period makes them vanish when the detector stops rather
        # than leaving a ghost fruit on screen for the rest of the run.
        self.declare_parameter("lifetime_s", 1.0)

        self.base_frame = self.get_parameter("base_frame").value
        self.fruit_r = float(self.get_parameter("fruit_radius_m").value)
        lt = float(self.get_parameter("lifetime_s").value)
        self.lifetime = DurationMsg(sec=int(lt), nanosec=int((lt % 1.0) * 1e9))

        self.K = None
        self.optical_frame = None
        self.goal = None
        self.target = None
        # FSM state tracking (Phase 8)
        self.fsm_state = "init"
        self.fsm_detail = ""
        self.search_sweep_count = 0
        self.search_sweep_max = 12
        self.pick_queue = []
        self.pick_queue_idx = 0
        self.current_target = None
        self.current_target_xyz = None
        self.bucket_pose = None
        self.tf_buf = tf2_ros.Buffer()
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self)

        self.pub = self.create_publisher(MarkerArray, "~/markers", 1)
        self.create_subscription(CameraInfo, "~/camera_info", self._on_info, 1)
        self.create_subscription(PotatoDetectionArray, "~/detections",
                                 self._on_det, 1)
        self.create_subscription(PointStamped, "~/goal_point", self._on_goal, 1)
        self.create_subscription(PointStamped, "~/target_point",
                                 self._on_target, 1)
        # FSM state subscriptions (Phase 8)
        self.create_subscription(String, "~/fsm_state", self._on_fsm_state, 1)
        self.create_subscription(String, "~/search_sweep", self._on_search_sweep, 1)
        self.get_logger().info(
            "detection_markers: publishing markers in frame %s, fallback "
            "fruit radius %.3f m (with FSM visualization)" % (self.base_frame, self.fruit_r))

    def _on_fsm_state(self, msg):
        """Parse FSM state JSON and update visualization state."""
        try:
            data = json.loads(msg.data)
            self.fsm_state = data.get("state", "unknown")
            self.current_target = data.get("target")
            target_xyz = data.get("target_xyz")
            if target_xyz:
                self.current_target_xyz = np.array(target_xyz, dtype=float)
            self.pick_queue = data.get("pick_queue", [])
            self.pick_queue_idx = data.get("pick_queue_idx", 0)
            bucket_pose = data.get("bucket_pose")
            if bucket_pose:
                self.bucket_pose = np.array(bucket_pose, dtype=float)
        except (json.JSONDecodeError, TypeError) as e:
            self.get_logger().warn("Invalid FSM state: %s" % e)

    def _on_search_sweep(self, msg):
        """Parse search sweep info."""
        try:
            data = json.loads(msg.data)
            self.search_sweep_count = data.get("sweep_count", 0)
            self.search_sweep_max = data.get("max_sweeps", 12)
        except (json.JSONDecodeError, TypeError) as e:
            self.get_logger().warn("Invalid search sweep: %s" % e)

    # ------------------------------------------------------------- callbacks
    def _on_info(self, m):
        # `.k`, NOT `.K` -- see the port notes.
        self.K = np.asarray(m.k, dtype=np.float64).reshape(3, 3)

    def _on_goal(self, m):
        self.goal = m

    def _on_target(self, m):
        self.target = m

    # ---------------------------------------------------------------- markers
    def _mk(self, ns, mid, mtype, frame, stamp):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = stamp
        m.ns = ns
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.lifetime = self.lifetime
        return m

    def _range_from_radius(self, d):
        """Camera-frame position of a detection that has no valid depth."""
        if self.K is None or self.optical_frame is None:
            return None
        r_px = 0.25 * ((d.u_max - d.u_min) + (d.v_max - d.v_min))
        if r_px < 1e-3:
            return None
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        Z = fx * self.fruit_r / r_px
        return np.array([(d.u_center - cx) * Z / fx,
                         (d.v_center - cy) * Z / fy, Z])

    def _base_from_optical(self):
        """(R, t) taking a camera-frame point into base_frame, or None.

        Returns None rather than raising, and the caller then simply does not
        draw the depthless detections. A tf lookup that fails during bring-up
        is normal -- robot_state_publisher may not have published yet -- and an
        exception here would kill the callback for the rest of the run.
        """
        if not self.optical_frame:
            return None
        try:
            tfm = self.tf_buf.lookup_transform(
                self.base_frame, self.optical_frame, Time(),
                timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException:
            return None
        t, q = tfm.transform.translation, tfm.transform.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R, np.array([t.x, t.y, t.z])

    def _on_det(self, msg):
        self.optical_frame = msg.header.frame_id or self.optical_frame
        arr = MarkerArray()

        # DELETEALL first: the detector's blob count changes frame to frame,
        # and without this a fruit that stops being detected keeps its marker
        # until the lifetime expires, which reads as a false positive.
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        stamp = msg.header.stamp
        T = self._base_from_optical()

        for i, d in enumerate(msg.detections):
            if d.table_frame_valid:
                diam = (d.long_axis_m if d.long_axis_m > 0
                        else 2.0 * self.fruit_r)
                p = np.array([d.table_x_m, d.table_y_m, d.table_z_m])
                colour, tag = RIPE, "depth"
            else:
                diam = 2.0 * self.fruit_r
                pc = self._range_from_radius(d)
                if pc is None or T is None:
                    continue
                p = T[0] @ pc + T[1]
                colour, tag = NODEPTH, "radius"

            s = self._mk("fruit", i, Marker.SPHERE, self.base_frame, stamp)
            s.pose.position = Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
            s.scale.x = s.scale.y = s.scale.z = float(diam)
            s.color = colour
            arr.markers.append(s)

            t = self._mk("label", i, Marker.TEXT_VIEW_FACING, self.base_frame,
                         stamp)
            t.pose.position = Point(x=float(p[0]), y=float(p[1]),
                                    z=float(p[2]) + 0.5 * diam + 0.012)
            t.scale.z = 0.016
            t.color = LABEL
            t.text = "%s %.0f%% %.0fmm %s" % (
                d.class_name, 100.0 * d.confidence, 1000.0 * diam, tag)
            arr.markers.append(t)

        if self.goal is not None:
            g = self._mk("goal", 0, Marker.SPHERE,
                         self.goal.header.frame_id or self.base_frame, stamp)
            g.pose.position = self.goal.point
            g.scale.x = g.scale.y = g.scale.z = 0.016
            g.color = GOAL
            arr.markers.append(g)

        if self.target is not None:
            k = self._mk("target", 0, Marker.SPHERE,
                         self.target.header.frame_id or self.base_frame, stamp)
            k.pose.position = self.target.point
            k.scale.x = k.scale.y = k.scale.z = 0.05
            k.color = TARGET
            arr.markers.append(k)

        # FSM state visualization (Phase 8)
        self._add_fsm_markers(arr, stamp)

        self.pub.publish(arr)

    def _add_fsm_markers(self, arr, stamp):
        """Add FSM state, search sweep, pick queue, and switch point markers."""
        # FSM state text marker
        state_color = FSM_STATE_COLORS.get(self.fsm_state, LABEL)
        state_text = self._mk("fsm_state", 0, Marker.TEXT_VIEW_FACING,
                              self.base_frame, stamp)
        state_text.pose.position = Point(x=0.0, y=0.0, z=0.5)
        state_text.scale.z = 0.03
        state_text.color = state_color
        state_text.text = "FSM: %s" % self.fsm_state.upper()
        arr.markers.append(state_text)

        # Search sweep progress (arc marker)
        if self.fsm_state in ("blob_search", "search_sweep") and self.search_sweep_max > 0:
            sweep = self._mk("search_sweep", 0, Marker.TEXT_VIEW_FACING,
                             self.base_frame, stamp)
            sweep.pose.position = Point(x=0.0, y=0.0, z=0.45)
            sweep.scale.z = 0.02
            sweep.color = FSM_SEARCH
            progress = self.search_sweep_count / max(1, self.search_sweep_max)
            sweep.text = "SEARCH SWEEP: %d/%d (%.0f%%)" % (
                self.search_sweep_count, self.search_sweep_max, 100*progress)
            arr.markers.append(sweep)

        # Pick queue visualization (list of candidate targets)
        if self.pick_queue:
            for i, c in enumerate(self.pick_queue):
                if not isinstance(c, dict):
                    continue
                xyz = c.get('xyz') or c.get('position')
                if xyz is None:
                    continue
                p = np.array(xyz, dtype=float)
                # Candidate sphere
                cand = self._mk("pick_queue", i, Marker.SPHERE,
                                self.base_frame, stamp)
                cand.pose.position = Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                cand.scale.x = cand.scale.y = cand.scale.z = 0.04
                # Highlight current target
                if i == self.pick_queue_idx:
                    cand.color = FSM_GRASP
                else:
                    cand.color = FSM_RANK
                arr.markers.append(cand)
                # Candidate label
                label = self._mk("pick_queue_label", i, Marker.TEXT_VIEW_FACING,
                                 self.base_frame, stamp)
                label.pose.position = Point(x=float(p[0]), y=float(p[1]),
                                            z=float(p[2]) + 0.05)
                label.scale.z = 0.014
                label.color = LABEL
                score = c.get('score', 0)
                dist = c.get('dist', 0)
                label.text = "#%d %s s=%.2f d=%.3f" % (i, c.get('id', '?'), score, dist)
                arr.markers.append(label)

        # IBVS/PBVS switch radius visualization (sphere at switch distance)
        if self.fsm_state in ("coarse_approach", "fine_approach") and self.current_target_xyz is not None:
            # picking_switch_radius_m from parameter (default 0.10)
            switch_r = 0.10
            switch = self._mk("switch_radius", 0, Marker.SPHERE,
                              self.base_frame, stamp)
            switch.pose.position = Point(
                x=float(self.current_target_xyz[0]),
                y=float(self.current_target_xyz[1]),
                z=float(self.current_target_xyz[2]))
            switch.scale.x = switch.scale.y = switch.scale.z = 2.0 * switch_r
            switch.color = _rgba(0.0, 1.0, 1.0, 0.15)  # transparent cyan
            arr.markers.append(switch)
            # Switch radius label
            sw_label = self._mk("switch_label", 0, Marker.TEXT_VIEW_FACING,
                                self.base_frame, stamp)
            sw_label.pose.position = Point(
                x=float(self.current_target_xyz[0]),
                y=float(self.current_target_xyz[1]),
                z=float(self.current_target_xyz[2]) + switch_r + 0.02)
            sw_label.scale.z = 0.014
            sw_label.color = _rgba(0.0, 1.0, 1.0, 0.9)
            sw_label.text = "PBVS/IBVS SWITCH (%.2fm)" % switch_r
            arr.markers.append(sw_label)

        # Bucket pose visualization
        if self.bucket_pose is not None:
            bucket = self._mk("bucket", 0, Marker.CYLINDER,
                              self.base_frame, stamp)
            bucket.pose.position = Point(
                x=float(self.bucket_pose[0]),
                y=float(self.bucket_pose[1]),
                z=float(self.bucket_pose[2]) + 0.05)
            bucket.scale.x = bucket.scale.y = 0.15  # diameter
            bucket.scale.z = 0.10  # height
            bucket.color = _rgba(0.6, 0.4, 0.2, 0.7)  # brown
            arr.markers.append(bucket)
            # Bucket approach point (outer surface)
            approach = self._mk("bucket_approach", 0, Marker.SPHERE,
                                self.base_frame, stamp)
            approach.pose.position = Point(
                x=float(self.bucket_pose[0]),
                y=float(self.bucket_pose[1]),
                z=float(self.bucket_pose[2]) + 0.13)
            approach.scale.x = approach.scale.y = approach.scale.z = 0.03
            approach.color = _rgba(0.2, 0.8, 0.2, 0.9)  # green
            arr.markers.append(approach)
            # Bucket label
            b_label = self._mk("bucket_label", 0, Marker.TEXT_VIEW_FACING,
                               self.base_frame, stamp)
            b_label.pose.position = Point(
                x=float(self.bucket_pose[0]),
                y=float(self.bucket_pose[1]),
                z=float(self.bucket_pose[2]) + 0.18)
            b_label.scale.z = 0.016
            b_label.color = LABEL
            b_label.text = "BUCKET (outer surface)"
            arr.markers.append(b_label)


def main(args=None):
    RT.init(args)
    node = DetectionMarkers()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
