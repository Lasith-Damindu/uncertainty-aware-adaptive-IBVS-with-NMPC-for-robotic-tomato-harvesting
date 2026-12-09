#!/usr/bin/env python3
"""pick_frame_capture -- what the camera saw when a pick's target was chosen.

A PURE OBSERVER, like pick_truth_logger. At the start of each selected pick it
saves the frame the ranking was made from and scores it against the simulator:

  pickNN_rgb.png          the colour frame
  pickNN_depth.npy/.png   the depth frame the detector was given (metres)
  pickNN_mask.png         the detector's segmentation mask
  pickNN_overlay.png      rgb + mask outline + ranked candidates + true fruit
  pickNN_candidates.json  every number behind the overlay

The frame saved is the LAST ONE RECEIVED BEFORE the pick began, with the joint
vector that was current when it arrived, so the projection of the true fruit
centres uses the pose the picture was taken from and not wherever the arm has
moved to since.

WHAT THE JSON DECIDES. For every true fruit near the target it reports how
much of its projected disc is covered by the mask and HOW MANY SEPARATE mask
components that cover is made of, and for every candidate which mask component
and which true fruit its projected centre lands in. One fruit carrying two
candidates in two components is a split; two fruit each carrying one is not;
candidates that land outside every fruit's disc point at range or extrinsics.
"""
import json
import os

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy, qos_profile_sensor_data)
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String

from visual_servo_core import vs_common as V

from ua_ibvs_sim.link_poses import LinkPoseCache
from ua_ibvs_sim.pick_truth_logger import ARM_JOINTS
from potato_arm_kinematics import arm_kin as K

LATCHED = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def to_array(msg):
    """sensor_msgs/Image -> ndarray, for the encodings this pipeline uses."""
    enc = msg.encoding.lower()
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        a = buf.reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[:, :, ::-1].copy() if enc == "rgb8" else a.copy()     # -> BGR
    if enc == "mono8":
        return buf.reshape(msg.height, msg.step)[:, :msg.width].copy()
    if enc == "32fc1":
        return np.frombuffer(bytes(msg.data), np.float32).reshape(
            msg.height, msg.width).copy()
    if enc == "16uc1":
        return np.frombuffer(bytes(msg.data), np.uint16).reshape(
            msg.height, msg.width).astype(np.float32) * 1e-3
    raise ValueError("unsupported encoding %r" % msg.encoding)


class PickFrameCapture(Node):
    def __init__(self):
        super().__init__("pick_frame_capture")
        d = self.declare_parameter
        d("output_dir", "results/pick_frames")
        d("sequencer", "grasp_sequencer")
        # Which attempts, comma separated ("1" or "1,3"); "all" = every one.
        # A string, because ROS cannot type an empty integer list.
        from rcl_interfaces.msg import ParameterDescriptor
        d("picks", "1", ParameterDescriptor(dynamic_typing=True))   # 1 or "1,3"
        d("image_topic", "/gemini305/color/image_raw")
        d("depth_topic", "")                 # "" = whatever the detector uses
        d("mask_topic", "/tomato_detector/mask_image")
        d("camera_info_topic", "/gemini305/color/camera_info")
        d("detector_node", "tomato_detector")
        d("fruit_prefix", "fruit_")
        d("jaw_link", "jaw_center_link")
        d("fruit_radius_m", 0.02735)
        d("gripper_len_m", K.GRIPPER_LEN_DEFAULT)
        # True fruit farther than this from the pick's target are left out of
        # the per-fruit table (they are still drawn).
        d("report_radius_m", 0.12)
        # A disc pixel whose depth is this much nearer than the fruit's front
        # surface is counted as occluded.
        d("occlusion_margin_m", 0.01)
        p = lambda n: self.get_parameter(n).value          # noqa: E731
        self.out = os.path.abspath(p("output_dir"))
        os.makedirs(self.out, exist_ok=True)
        self.seq = p("sequencer")
        spec = str(p("picks")).strip().lower()
        self.picks = (set() if spec in ("", "all") else
                      set(int(v) for v in spec.split(",") if v.strip()))
        self.fruit_prefix = p("fruit_prefix")
        self.jaw_link = p("jaw_link")
        self.fruit_r = float(p("fruit_radius_m"))
        self.gripper_len = float(p("gripper_len_m"))
        self.report_radius = float(p("report_radius_m"))
        self.occ_margin = float(p("occlusion_margin_m"))
        self.detector = p("detector_node")
        self.depth_topic = p("depth_topic")

        self.q = None
        self.Kmat = None
        self.rgb = self.depth = self.mask = None      # (array, q, stamp)
        self._attempted = 0
        self.saved = 0
        self._depth_sub = None

        self.poses = LinkPoseCache(self)
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.create_subscription(CameraInfo, p("camera_info_topic"), self._on_info, 1)
        self.create_subscription(Image, p("image_topic"),
                                 lambda m: self._keep("rgb", m), qos_profile_sensor_data)
        self.create_subscription(Image, p("mask_topic"),
                                 lambda m: self._keep("mask", m), 5)
        self.create_subscription(String, "/%s/fsm_state" % self.seq,
                                 self._on_fsm, LATCHED)
        self.create_timer(1.0, self._find_depth)
        self.get_logger().info("pick_frame_capture: saving to %s" % self.out)

    # ------------------------------------------------------------ plumbing
    def _find_depth(self):
        """Subscribe to the depth stream the DETECTOR is actually fed."""
        if self._depth_sub is not None:
            return
        topic = self.depth_topic
        if not topic:
            try:
                subs = self.get_subscriber_names_and_types_by_node(self.detector, "/")
            except Exception:                               # node not up yet
                return
            images = [t for t, ty in subs if "sensor_msgs/msg/Image" in ty]
            depth = [t for t in images if "depth" in t]
            if not depth:
                return
            topic = depth[0]
        self._depth_sub = self.create_subscription(
            Image, topic, lambda m: self._keep("depth", m), qos_profile_sensor_data)
        self.depth_topic = topic
        self.get_logger().info("depth frames from %s" % topic)

    def _on_js(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in ARM_JOINTS):
            self.q = np.array([pos[j] for j in ARM_JOINTS])

    def _on_info(self, msg):
        self.Kmat = np.array(msg.k, float).reshape(3, 3)

    def _keep(self, what, msg):
        if self.q is None:
            return
        try:
            arr = to_array(msg)
        except ValueError as e:
            self.get_logger().warn("%s: %s" % (what, e), throttle_duration_sec=10.0)
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        setattr(self, what, (arr, self.q.copy(), stamp))

    def _on_fsm(self, msg):
        try:
            s = json.loads(msg.data)
        except ValueError:
            return
        attempted = int(s.get("picks_attempted", 0))
        if attempted <= self._attempted:
            return
        self._attempted = attempted
        if self.picks and attempted not in self.picks:
            return
        try:
            self._save(attempted, s)
        except Exception as e:                              # never kill the run
            self.get_logger().error("pick %d: capture failed: %r" % (attempted, e))

    # ------------------------------------------------------------- geometry
    def _project(self, p_base, q):
        R_opt, p_cam = V.camera_pose(q)
        pc = R_opt.T @ (np.asarray(p_base, float) - p_cam)
        if pc[2] < 1e-3:
            return None
        fx, fy, cx, cy = self.Kmat[0, 0], self.Kmat[1, 1], self.Kmat[0, 2], self.Kmat[1, 2]
        return (float(cx + fx * pc[0] / pc[2]), float(cy + fy * pc[1] / pc[2]),
                float(pc[2]), float(fx * self.fruit_r / pc[2]))

    # ----------------------------------------------------------------- save
    def _save(self, index, s):
        if self.rgb is None or self.Kmat is None:
            raise RuntimeError("no colour frame / camera_info yet")
        rgb, q, stamp = self.rgb
        h, w = rgb.shape[:2]
        tag = os.path.join(self.out, "pick%02d" % index)
        cv2.imwrite(tag + "_rgb.png", rgb)

        mask = None
        if self.mask is not None:
            mask = self.mask[0] > 0
            cv2.imwrite(tag + "_mask.png", self.mask[0])
        depth = None
        if self.depth is not None:
            depth = self.depth[0]
            np.save(tag + "_depth.npy", depth)
            fin = np.isfinite(depth) & (depth > 0)
            vis = np.zeros(depth.shape, np.uint8)
            if fin.any():
                lo, hi = np.percentile(depth[fin], [2, 98])
                vis[fin] = np.clip(255 * (1 - (depth[fin] - lo) / max(hi - lo, 1e-6)),
                                   1, 255).astype(np.uint8)
            cv2.imwrite(tag + "_depth.png", cv2.applyColorMap(vis, cv2.COLORMAP_TURBO))

        n_comp, labels = (cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
                          if mask is not None else (1, np.zeros((h, w), np.int32)))
        yy, xx = np.mgrid[0:h, 0:w]

        # World -> base from the one link both frames share, at the frame's q.
        jaw_w = self.poses.position(self.jaw_link)
        base_off = (np.asarray(jaw_w, float) - K.jaw_position(self.q, self.gripper_len)
                    if jaw_w is not None else None)
        target = np.asarray(s["target_xyz"], float) if s.get("target_xyz") else None

        fruit = []
        if base_off is not None:
            for name, pw in sorted(self.poses.matching(self.fruit_prefix).items()):
                if name.endswith(("_visual", "_collision")):
                    continue
                pb = np.asarray(pw, float) - base_off
                pr = self._project(pb, q)
                if pr is None:
                    continue
                u, v, Z, r = pr
                rec = dict(name=name, xyz_base=[round(float(x), 5) for x in pb],
                           u=round(u, 1), v=round(v, 1), Z_m=round(Z, 4),
                           r_px=round(r, 1),
                           dist_to_target_m=(round(float(np.linalg.norm(pb - target)), 4)
                                             if target is not None else None),
                           in_frame=bool(-r < u < w + r and -r < v < h + r))
                if rec["in_frame"]:
                    disc = (xx - u) ** 2 + (yy - v) ** 2 <= r * r
                    n = int(disc.sum())
                    rec["disc_px"] = n
                    if n and mask is not None:
                        inside = labels[disc & mask]
                        comps = {int(c): int((inside == c).sum()) for c in np.unique(inside)}
                        rec["mask_cover_frac"] = round(sum(comps.values()) / n, 3)
                        rec["mask_components"] = comps
                    if n and depth is not None and depth.shape == disc.shape:
                        dd = depth[disc]
                        ok = np.isfinite(dd) & (dd > 0)
                        rec["depth_valid_frac"] = round(float(ok.mean()), 3)
                        rec["occluded_frac"] = round(float(
                            (ok & (dd < Z - self.fruit_r - self.occ_margin)).sum() / n), 3)
                fruit.append(rec)

        cands = []
        for i, c in enumerate(s.get("pick_queue", [])):
            pr = self._project(c["xyz"], q)
            rec = dict(rank=i, id=c.get("id"), score=round(c["score"], 4),
                       dist_m=round(c["dist"], 4),
                       xyz_base=[round(float(x), 5) for x in c["xyz"]],
                       is_pick_target=(c.get("id") == s.get("target")))
            if pr is not None:
                u, v, Z, _ = pr
                rec.update(u=round(u, 1), v=round(v, 1), Z_m=round(Z, 4))
                ui, vi = int(round(u)), int(round(v))
                if 0 <= ui < w and 0 <= vi < h:
                    comp = int(labels[vi, ui])
                    rec["mask_component"] = comp
                    if comp:
                        m = labels == comp
                        area = int(m.sum())
                        rec["component_area_px"] = area
                        rec["component_equiv_radius_px"] = round(float(np.sqrt(area / np.pi)), 1)
                        rec["component_centroid_uv"] = [round(float(xx[m].mean()), 1),
                                                        round(float(yy[m].mean()), 1)]
                    if depth is not None and depth.shape == (h, w):
                        rec["depth_at_centre_m"] = round(float(depth[vi, ui]), 4)
                inside = [(f["name"], float(np.hypot(f["u"] - u, f["v"] - v)), f["r_px"])
                          for f in fruit if f["in_frame"]]
                inside = sorted((x for x in inside if x[1] <= x[2]), key=lambda x: x[1])
                rec["inside_true_fruit"] = [dict(name=n, offset_px=round(o, 1), r_px=r)
                                            for n, o, r in inside]
                near = sorted(fruit, key=lambda f: np.linalg.norm(
                    np.asarray(f["xyz_base"]) - np.asarray(c["xyz"])))[:1]
                if near:
                    e = np.asarray(near[0]["xyz_base"]) - np.asarray(c["xyz"], float)
                    _, p_cam = V.camera_pose(q)
                    ray = np.asarray(c["xyz"], float) - p_cam
                    ray /= max(float(np.linalg.norm(ray)), 1e-9)
                    dep = float(e @ ray)
                    rec.update(nearest_true_fruit=near[0]["name"],
                               err_norm_m=round(float(np.linalg.norm(e)), 4),
                               depth_err_m=round(dep, 4),
                               lateral_err_m=round(float(np.linalg.norm(e - dep * ray)), 4))
            cands.append(rec)

        # ---------------------------------------------------------- overlay
        over = rgb.copy()
        if mask is not None:
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(over, cnts, -1, (255, 255, 0), 1)          # cyan
        scale = 2
        over = cv2.resize(over, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for f in fruit:
            if not f["in_frame"]:
                continue
            near = (f["dist_to_target_m"] is not None
                    and f["dist_to_target_m"] <= self.report_radius)
            col = (0, 255, 0) if near else (0, 120, 0)
            c = (int(f["u"] * scale), int(f["v"] * scale))
            cv2.circle(over, c, int(f["r_px"] * scale), col, 1)
            cv2.drawMarker(over, c, col, cv2.MARKER_CROSS, 8, 1)
            if near:
                cv2.putText(over, f["name"].replace("fruit_", "f"),
                            (c[0] + 5, c[1] - 5), font, 0.4, col, 1, cv2.LINE_AA)
        for cnd in cands:
            if "u" not in cnd:
                continue
            col = (0, 0, 255) if cnd["is_pick_target"] else (255, 0, 255)
            c = (int(cnd["u"] * scale), int(cnd["v"] * scale))
            cv2.drawMarker(over, c, col, cv2.MARKER_TILTED_CROSS, 14, 2)
            cv2.putText(over, "c%d id%s" % (cnd["rank"], cnd["id"]),
                        (c[0] + 8, c[1] + 14), font, 0.45, col, 1, cv2.LINE_AA)
        legend = ["green circle+cross: TRUE fruit (r=%.1f mm)" % (self.fruit_r * 1e3),
                  "red X: pick target   magenta X: other ranked candidates",
                  "cyan: detector mask outline"]
        for i, t in enumerate(legend):
            cv2.putText(over, t, (8, 18 + 16 * i), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(tag + "_overlay.png", over)
        # A tight crop around the target is what a person actually reads.
        tgt = next((c for c in cands if c["is_pick_target"] and "u" in c), None)
        if tgt is not None:
            half = 110
            x0 = int(np.clip(tgt["u"] * scale - half, 0, w * scale - 2 * half))
            y0 = int(np.clip(tgt["v"] * scale - half, 0, h * scale - 2 * half))
            crop = over[y0:y0 + 2 * half, x0:x0 + 2 * half]
            cv2.imwrite(tag + "_overlay_zoom.png",
                        cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))

        report = dict(
            pick=index, target_id=s.get("target"), target_xyz_base=s.get("target_xyz"),
            frame_stamp_sim_s=stamp, q_rad=[float(x) for x in q],
            image_size=[w, h], K=[float(x) for x in self.Kmat.ravel()],
            depth_topic=self.depth_topic or None,
            mask_components_total=int(n_comp - 1),
            fruit_radius_m=self.fruit_r,
            candidates=cands,
            true_fruit_near_target=[f for f in fruit if f["dist_to_target_m"] is not None
                                    and f["dist_to_target_m"] <= self.report_radius],
            true_fruit_in_frame=sum(1 for f in fruit if f["in_frame"]))
        with open(tag + "_candidates.json", "w") as fh:
            json.dump(report, fh, indent=1)
        self.saved += 1
        self.get_logger().info("pick %d: saved %s_{rgb,depth,mask,overlay}.png and "
                               "_candidates.json (%d candidates, %d true fruit near target)"
                               % (index, tag, len(cands),
                                  len(report["true_fruit_near_target"])))


def main():
    rclpy.init()
    node = PickFrameCapture()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print("pick_frame_capture: %d pick(s) saved in %s" % (node.saved, node.out))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
