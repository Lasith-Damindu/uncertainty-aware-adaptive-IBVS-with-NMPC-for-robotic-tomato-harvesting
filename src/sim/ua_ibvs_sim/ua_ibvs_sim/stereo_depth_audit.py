#!/usr/bin/env python3
"""Where genuine stereo depth has GAPS, and how wrong it is where it has none.

    ros2 run ua_ibvs_sim stereo_depth_audit --ros-args \
        -p window_sim_s:=20.0 -p out:=/path/audit.json \
        -p left_frame:=camera_left_optical_frame

Compares the stereo-matched depth (/gemini305/stereo/depth/image_raw) against
the renderer's ground truth (/gemini305/depth_gt/image_raw) pixel for pixel, on
frames paired by IDENTICAL stamp (both come from the same left render), over a
SIM-time window. Nothing is filled or smoothed: this reports the gaps.

THE REFERENCE SET is every pixel whose ground truth lies inside the 305's
operating range, i.e. what a perfect 305 could have measured. Over it:

  fill              matched & in range / in range. 1 - fill is the gap.
  spurious          matched where the truth is OUT of range / matched.
  abs / rel error   |Z_stereo - Z_gt| on matched pixels, median and p95.
  by range bin      the same, split at the spec's ideal/operating limits.
  by texture        fill per quartile of local image gradient. Passive
                    stereo fails on untextured surfaces; a projector is what
                    an ACTIVE camera adds there. The Gemini 305 has none, so
                    these gaps are real device behaviour, but they are the
                    number that answers "what does the missing pattern cost".
  left band         the first numDisparities columns the right imager cannot
                    see, reported apart so it is not blamed on texture.
  fruit ROIs        fill and error inside each detection's box, which is what
                    the detector and the hybrid law actually sample.
  effective HFOV    the columns where fill exceeds 50 %, as an angle, against
                    the 305's published 88 deg depth FOV.
"""
import json
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from visual_servo_core import node_runtime as RT
from sensor_msgs.msg import Image

from ua_ibvs_sim import gemini305 as G305

try:
    from potato_arm_msgs.msg import PotatoDetectionArray
except ImportError:                                        # noqa: BLE001
    PotatoDetectionArray = None

SENSOR_QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


def _stamp(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def _img32(msg):
    return (np.frombuffer(bytes(msg.data), dtype=np.float32)
            .reshape(msg.height, msg.width))


def _gray(msg):
    a = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    ch = len(a) // (msg.height * msg.width)
    a = a.reshape(msg.height, msg.width, ch).astype(np.float32)
    return a.mean(axis=2) if ch > 1 else a[..., 0]


def _texture(gray, k=7):
    """Local mean absolute gradient over a k x k box. Pure numpy."""
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
    g = np.abs(gx) + np.abs(gy)
    c = np.cumsum(np.cumsum(np.pad(g, ((1, 0), (1, 0))), 0), 1)
    r = k // 2
    h, w = g.shape
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    s = (c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0])
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return s / area


class Audit(Node):

    def __init__(self):
        super().__init__("stereo_depth_audit")
        from rcl_interfaces.msg import ParameterDescriptor
        d = self.declare_parameter
        # dynamic typing: `-p window_sim_s:=20` arrives as an INTEGER and a
        # DOUBLE declaration refuses it (MEASURED: the audit died on startup).
        d("window_sim_s", 20.0, ParameterDescriptor(dynamic_typing=True))
        d("out", "")
        d("stereo_topic", "/gemini305/stereo/depth/image_raw")
        d("gt_topic", "/gemini305/depth_gt/image_raw")
        d("color_topic", "/gemini305/color/image_raw")
        d("detections_topic", "/tomato_detector/detections")
        p = lambda n: self.get_parameter(n).value         # noqa: E731
        self.window, self.out = float(p("window_sim_s")), p("out")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])

        spec = G305.load()
        self.geo = G305.sim_geometry(spec)
        self.zmin, self.zmax = self.geo["min_range_m"], self.geo["max_range_m"]
        self.ideal = (float(spec["range"]["ideal_min_m"]),
                      float(spec["range"]["ideal_max_m"]))
        self.band = G305.disparity_range_px(spec, self.geo)
        self.depth_hfov_deg = float(spec["depth"]["hfov_deg"])
        self.bins = sorted({self.zmin, self.ideal[0], 0.15, 0.30,
                            self.ideal[1], self.zmax})

        self.st, self.gt, self.col, self.det = {}, {}, {}, {}
        self.frames = 0
        self.t0 = None
        self.acc = dict(M=0, SM=0, S=0, SnotM=0, band_M=0, band_SM=0)
        self.err_abs, self.err_rel, self.err_z = [], [], []
        self.bin_M = np.zeros(len(self.bins) - 1)
        self.bin_SM = np.zeros(len(self.bins) - 1)
        self.tex_vals, self.tex_hit = [], []
        self.col_M = np.zeros(self.geo["width"])
        self.col_SM = np.zeros(self.geo["width"])
        self.rois = []
        self.done = False

        self.create_subscription(Image, p("stereo_topic"),
                                 lambda m: self._put(self.st, m), SENSOR_QOS)
        self.create_subscription(Image, p("gt_topic"),
                                 lambda m: self._put(self.gt, m), SENSOR_QOS)
        self.create_subscription(Image, p("color_topic"),
                                 lambda m: self._put(self.col, m), SENSOR_QOS)
        if PotatoDetectionArray is not None:
            self.create_subscription(PotatoDetectionArray, p("detections_topic"),
                                     lambda m: self._put(self.det, m), 10)
        self.create_timer(0.5, self._tick)

    def _put(self, store, msg):
        store[_stamp(msg.header)] = msg
        while len(store) > 40:
            store.pop(min(store))
        self._pair()

    def _pair(self):
        for s in sorted(set(self.st) & set(self.gt)):
            st, gt = self.st.pop(s), self.gt.pop(s)
            self._frame(s, st, gt, self.col.get(s), self.det.get(s))

    def _frame(self, stamp, st_msg, gt_msg, col_msg, det_msg):
        zs, zg = _img32(st_msg), _img32(gt_msg)
        M = np.isfinite(zg) & (zg >= self.zmin) & (zg <= self.zmax)
        S = np.isfinite(zs)
        SM = S & M
        a = self.acc
        a["M"] += int(M.sum()); a["SM"] += int(SM.sum())
        a["S"] += int(S.sum()); a["SnotM"] += int((S & ~M).sum())
        a["band_M"] += int(M[:, :self.band].sum())
        a["band_SM"] += int(SM[:, :self.band].sum())
        self.col_M += M.sum(axis=0)
        self.col_SM += SM.sum(axis=0)
        if SM.any():
            e = np.abs(zs[SM] - zg[SM])
            idx = np.random.default_rng(self.frames).choice(
                e.size, size=min(e.size, 4000), replace=False)
            self.err_abs.extend(e[idx].tolist())
            self.err_rel.extend((e[idx] / zg[SM][idx]).tolist())
            self.err_z.extend(zg[SM][idx].tolist())
        bi = np.digitize(zg, self.bins) - 1
        for i in range(len(self.bins) - 1):
            sel = M & (bi == i)
            self.bin_M[i] += sel.sum()
            self.bin_SM[i] += (sel & S).sum()
        if col_msg is not None:
            tex = _texture(_gray(col_msg))
            sel = M.copy()
            sel[:, :self.band] = False       # the band is not a texture effect
            rng = np.random.default_rng(self.frames + 1)
            ys, xs = np.nonzero(sel)
            if ys.size:
                k = rng.choice(ys.size, size=min(ys.size, 4000), replace=False)
                self.tex_vals.extend(tex[ys[k], xs[k]].tolist())
                self.tex_hit.extend(S[ys[k], xs[k]].astype(int).tolist())
        if det_msg is not None:
            for dd in det_msg.detections:
                u0, u1 = int(max(0, dd.u_min)), int(min(zs.shape[1], dd.u_max + 1))
                v0, v1 = int(max(0, dd.v_min)), int(min(zs.shape[0], dd.v_max + 1))
                if u1 <= u0 or v1 <= v0:
                    continue
                m, s = M[v0:v1, u0:u1], S[v0:v1, u0:u1]
                roi = dict(u=float(dd.u_center), v=float(dd.v_center),
                           px_in_range=int(m.sum()),
                           fill=float((m & s).sum() / m.sum()) if m.sum() else None,
                           in_left_band=bool(u0 < self.band))
                if (m & s).any():
                    ee = np.abs(zs[v0:v1, u0:u1][m & s] - zg[v0:v1, u0:u1][m & s])
                    roi["z_gt_med"] = float(np.median(zg[v0:v1, u0:u1][m]))
                    roi["abs_err_med_m"] = float(np.median(ee))
                self.rois.append(roi)
        self.frames += 1

    def _tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now <= 0.0:
            return
        if self.t0 is None:
            self.t0 = now
        if now - self.t0 >= self.window and not self.done:
            self.done = True
            self._report(now - self.t0)
            raise SystemExit(0)

    def _report(self, span):
        a = self.acc
        fx = self.geo["fx"]
        res = dict(window_sim_s=span, frames_paired=self.frames,
                   operating_range_m=[self.zmin, self.zmax],
                   left_band_px=self.band,
                   fill=a["SM"] / a["M"] if a["M"] else None,
                   gap=1 - a["SM"] / a["M"] if a["M"] else None,
                   spurious=a["SnotM"] / a["S"] if a["S"] else None,
                   fill_left_band=a["band_SM"] / a["band_M"] if a["band_M"] else None,
                   fill_outside_band=((a["SM"] - a["band_SM"]) / (a["M"] - a["band_M"])
                                      if a["M"] - a["band_M"] else None))
        if self.err_abs:
            ea, er = np.array(self.err_abs), np.array(self.err_rel)
            res.update(abs_err_med_m=float(np.median(ea)),
                       abs_err_p95_m=float(np.percentile(ea, 95)),
                       rel_err_med=float(np.median(er)),
                       rel_err_p95=float(np.percentile(er, 95)))
        rows = []
        ez, er = np.array(self.err_z), np.array(self.err_rel)
        for i in range(len(self.bins) - 1):
            lo, hi = self.bins[i], self.bins[i + 1]
            sel = (ez >= lo) & (ez < hi)
            rows.append(dict(z_lo=lo, z_hi=hi, px_in_range=int(self.bin_M[i]),
                             fill=(float(self.bin_SM[i] / self.bin_M[i])
                                   if self.bin_M[i] else None),
                             rel_err_med=float(np.median(er[sel])) if sel.any() else None,
                             rel_err_p95=(float(np.percentile(er[sel], 95))
                                          if sel.any() else None)))
        res["by_range"] = rows
        if self.tex_vals:
            tv, th = np.array(self.tex_vals), np.array(self.tex_hit)
            qs = np.percentile(tv, [0, 25, 50, 75, 100])
            res["by_texture_quartile"] = [
                dict(grad_lo=float(qs[i]), grad_hi=float(qs[i + 1]),
                     fill=float(th[(tv >= qs[i]) & (tv <= qs[i + 1])].mean()))
                for i in range(4)]
        cf = np.where(self.col_M > 0, self.col_SM / np.maximum(self.col_M, 1), 0.0)
        good = np.nonzero(cf > 0.5)[0]
        if good.size:
            ang = lambda u: math.degrees(math.atan((u - self.geo["cx"]) / fx))  # noqa: E731
            res["effective_depth_hfov_deg"] = ang(good[-1] + 1) - ang(good[0])
            res["depth_hfov_spec_deg"] = self.depth_hfov_deg
        fr = [r for r in self.rois if r["fill"] is not None]
        res["fruit_rois"] = dict(
            n=len(self.rois), n_with_range=len(fr),
            fill_med=float(np.median([r["fill"] for r in fr])) if fr else None,
            zero_fill=sum(1 for r in fr if r["fill"] == 0.0),
            abs_err_med_m=(float(np.median([r["abs_err_med_m"] for r in fr
                                            if "abs_err_med_m" in r]))
                           if any("abs_err_med_m" in r for r in fr) else None),
            in_left_band=sum(1 for r in self.rois if r["in_left_band"]))
        txt = json.dumps(res, indent=1)
        print(txt, flush=True)
        if self.out:
            with open(self.out, "w") as fh:
                fh.write(txt)


def main(args=None):
    RT.init(args)
    node = Audit()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
