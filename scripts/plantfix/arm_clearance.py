#!/usr/bin/env python3
"""pick_place knock-ons by the arm (user decision 2026-10-28, item 5): how
close each arm collision body came to each fruit, and which body was nearest
a fruit that fell without being gripped.

Replays the recorder: joint_states (10 Hz) through the simulated arm's URDF
(fruit_bench.xacro_urdf) and search_motion.CollisionGuard's own collision
primitives, against fruit_ground_truth (2 Hz) spheres of the radii fruit_field
logged ("hung fruit_NN ... r=..."). base_link's world offset is the launch's
own (scene_geometry.base_xyz_world for the recorded scene and arm; --world W
for a run that named a world).
A fruit "fell" when it left its rest position (where it hung when the
sequencer started) by more than --moved (m); the target being carried counts
too, so read the pick timeline beside it.

Usage (in the container): arm_clearance.py PP_DIR [--moved 0.02] [--window 1.5] [--world W] [--trace fruit_NN] [--stages] [--trusses PATTERN] [--detmap MARGIN]"""
import glob
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xlsx_rows import rows  # noqa: E402


def arg(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def table(x, sheet):
    r = list(rows(x, sheet))
    return r[0], r[1:]


def base_offset(det, gt):
    """Mode of (ground truth - detection) over the first second: detections are
    base_link, ground truth is world."""
    h, d = det
    i = {k: h.index(k) for k in ("t_sim_s", "base_x_m", "base_y_m", "base_z_m")}
    first = [np.array([float(r[i[k]]) for k in ("base_x_m", "base_y_m", "base_z_m")])
             for r in d if r and float(r[i["t_sim_s"]]) < 1.0]
    t0 = min(gt)
    g = list(gt[t0].values())
    cand = np.array([gg - dd for dd in first for gg in g])
    best = max(cand, key=lambda c: int(np.sum(np.linalg.norm(cand - c, axis=1) < 0.01)))
    near = cand[np.linalg.norm(cand - best, axis=1) < 0.01]
    return near.mean(axis=0), len(near), len(first)


def dist_to_shape(p, T, ext, cyl, sphere):
    """Point to one CollisionGuard primitive (box half-extents / capsule-less
    cylinder / sphere), in the frame T maps from."""
    q = T[:3, :3].T @ (p - T[:3, 3])
    if sphere:
        return float(np.linalg.norm(q) - ext[0])
    if cyl:
        r, h = ext[0], ext[2]
        dr, dz = np.hypot(q[0], q[1]) - r, abs(q[2]) - h
        return float(np.hypot(max(dr, 0), max(dz, 0)) + min(max(dr, dz), 0))
    o = np.abs(q) - ext
    return float(np.linalg.norm(np.maximum(o, 0)) + min(o.max(), 0))


def main():
    from visual_servo_control.fruit_bench import xacro_urdf
    from visual_servo_control.search_motion import CollisionGuard
    from visual_servo_core import vs_common as V
    from ament_index_python.packages import get_package_share_directory

    d = sys.argv[1]
    moved, window = arg("--moved", 0.02), arg("--window", 1.5)
    x = glob.glob(os.path.join(d, "run_*.xlsx"))[0]
    log = open(os.path.join(d, "run.log"), errors="replace").read()
    radius = {m.group(1): float(m.group(2)) for m in
              re.finditer(r"hung (fruit_\d+) on \S+ at world \([^)]*\), r=([\d.]+) m", log)}

    hg, g = table(x, "fruit_ground_truth")
    gt = {}
    for r in g:
        if r and r[0]:
            gt.setdefault(float(r[0]), {})[r[1]] = np.array([float(v) for v in r[2:5]])
    # base_link in the world: the launch's own derivation (pick_place.launch.py
    # calls scene_geometry.base_xyz_world with an empty world for the default
    # run), from the recorder's scene/arm; --world for a run that set one
    from ua_ibvs_sim import scene_geometry as SG
    info = dict(r[:2] for r in rows(x, "run_info") if r and len(r) > 1)
    world = sys.argv[sys.argv.index("--world") + 1] if "--world" in sys.argv else ""
    off = np.array(SG.base_xyz_world(info["scene"], info["arm"], world, objective=None))
    chk, n_match, n_det = base_offset(table(x, "detections"), gt)
    print("base_link world offset %s (scene_geometry, %s / %s, world %r); first detections "
          "suggest %s (%d of %d within 1 cm)" % (np.round(off, 4), info["scene"], info["arm"],
                                                 world, np.round(chk, 4), n_match, n_det))

    hj, js = table(x, "joint_states")
    ji = [hj.index(n) for n in V.JOINT_ORDER]
    jg = hj.index("gripper")
    share = get_package_share_directory("ua_ibvs_sim")
    cfg = SimpleNamespace(search_collision_margin_m=0.0, min_gripper_plant_distance_m=0.0,
                          min_camera_target_distance_m=0.0)
    guard = CollisionGuard(xacro_urdf(), os.path.join(share, "models", "single_plant", "model.sdf"),
                           os.path.join(share, "models"), off, list(V.JOINT_ORDER), 0.03, cfg)

    tg = np.array(sorted(gt))
    _, st = table(x, "stages")
    stages = [(float(r[0]), r[1]) for r in st if r and r[0]]
    # rest = where each fruit hangs when the sequencer starts (after its
    # static wait); fruit_field spawns the crop over the first seconds
    t_go = min([t for t, s in stages if s != "waiting"], default=tg[0])
    t_rest = tg[np.searchsorted(tg, t_go)]
    rest = gt[t_rest]
    print("rest positions at t=%.2f (first stage after the static wait at %.2f): %d fruit"
          % (t_rest, t_go, len(rest)))
    fell = {}
    for t in tg[tg >= t_rest]:
        for f, p in gt[t].items():
            if f in rest and f not in fell and np.linalg.norm(p - rest[f]) > moved:
                fell[f] = t
    stage_at = lambda t: max([s for s in stages if s[0] <= t], default=(0, "-"))[1]  # noqa: E731

    # clearance of every body to every fruit, at every joint sample
    near = {}   # fruit -> list of (t, clearance, body), every body
    jd = {}     # t -> fruit -> jaw centre distance
    for r in js:
        if not r or not r[0]:
            continue
        t = float(r[0])
        q = [float(r[i]) for i in ji]
        guard.grip = float(r[jg])
        poses = guard.transforms(q)
        i = np.searchsorted(tg, t, side="right") - 1
        if i < 0:
            continue
        tf = tg[i]     # the last ground truth at or before this joint sample
        for f, p in gt[tf].items():
            if f in fell and tf >= fell[f]:
                continue
            pb = p - off
            per = {}
            for n, T, e, c, s in guard.shapes:
                per[n] = min(per.get(n, 9.0), dist_to_shape(pb, poses[n] @ T, e, c, s))
            for n, dd in per.items():
                near.setdefault(f, []).append((t, dd - radius.get(f, 0.0), n))
            jaw = 0.5 * (poses["left_finger_link"][:3, 3] + poses["right_finger_link"][:3, 3])
            jd.setdefault(t, {})[f] = float(np.linalg.norm(pb - jaw))

    print("\nfruit that left their first position by > %.3f m (ground truth, %.1f Hz):"
          % (moved, 1.0 / np.median(np.diff(tg))))
    for f, t in sorted(fell.items(), key=lambda kv: kv[1]):
        w = [e for e in near.get(f, []) if t - window <= e[0] <= t]
        if not w:
            print("  %s at t=%.2f (%s): no joint sample in the window" % (f, t, stage_at(t)))
            continue
        m = min(w, key=lambda e: e[1])
        bodies = {}
        for e in w:
            bodies[e[2]] = min(bodies.get(e[2], 9.0), e[1])
        print("  %s moved by t=%.2f (stage %s); nearest body in the %.1f s before: %s "
              "at %.4f m surface clearance, t=%.2f (stage %s)"
              % (f, t, stage_at(t), window, m[2], m[1], m[0], stage_at(m[0])))
        print("      per body: " + ", ".join("%s %.4f" % kv for kv in sorted(bodies.items(), key=lambda kv: kv[1])[:5]))

    if "--trace" in sys.argv:
        f = sys.argv[sys.argv.index("--trace") + 1]
        t1 = fell.get(f, max(e[0] for e in near[f]))
        print("\n%s, nearest body per joint sample, %.1f s before it moved:" % (f, 2 * window))
        by_t = {}
        for e in near[f]:
            if t1 - 2 * window <= e[0] <= t1 and (e[0] not in by_t or e[1] < by_t[e[0]][1]):
                by_t[e[0]] = e
        for _, e in sorted(by_t.items()):
            print("  t=%.2f %-8s %+.4f m %s" % (e[0], stage_at(e[0])[:8], e[1], e[2]))

    def jaw_dist(t0, t1):
        """fruit -> its closest jaw-centre distance in [t0, t1)"""
        out = {}
        for t, row in jd.items():
            if t0 <= t < t1:
                for f, v in row.items():
                    out[f] = min(out.get(f, 9.0), v)
        return out

    if "--stages" in sys.argv:
        # per stage window: closest NON-target fruit, fingers/jaw apart from
        # the rest of the arm (target = the fruit nearest the jaw centre at
        # the end of the window's pick, i.e. before the next view/lost stage)
        fingers = ("left_finger_link", "right_finger_link")
        fixed = {n for n, *_ in guard.shapes if guard.groups.get(n) == "base_link"}
        bounds = stages + [(1e9, "end")]
        print("\nper stage: closest non-target fruit (surface clearance), fingers | rest of the "
              "MOVING arm (not %s, fixed to base_link)" % ", ".join(sorted(fixed)))
        for (t0, s), (t1, _) in zip(bounds, bounds[1:]):
            if s not in ("coarse_approach", "fine_approach", "grasp", "view_acquisition"):
                continue
            w = {f: [e for e in near[f] if t0 <= e[0] < t1] for f in near}
            jaw_end = [e for f in w for e in w[f]]
            if not jaw_end:
                continue
            jaw = jaw_dist(t0, t1)
            tgt = min(jaw, key=jaw.get) if s in ("fine_approach", "grasp") and jaw else None
            def best(finger):
                c = [(e[1], f, e[2], e[0]) for f in w if f != tgt for e in w[f]
                     if e[2] not in fixed and (e[2] in fingers) == finger]
                return min(c) if c else None
            g, a = best(True), best(False)
            fmt = lambda b: "-" if b is None else "%+.4f %s by %s (t=%.2f)" % b  # noqa: E731
            print("  %-17s %7.2f-%7.2f target %-8s | %s | %s" % (s, t0, t1, tgt or "-", fmt(g), fmt(a)))

    if "--trusses" in sys.argv:
        # the scene's trusses as the sequencer's approach_body_clearance sees
        # them: per stage, the closest moving body to any truss
        from visual_servo_control import approach_clearance as AC
        pat = sys.argv[sys.argv.index("--trusses") + 1]
        seg, names = AC.truss_cylinders(os.path.join(share, "models", "single_plant", "model.sdf"), pat)
        seg[:, 0:3] -= off
        seg[:, 3:6] -= off
        c, r, idx = AC.segment_spheres(seg)
        lab = [names[i].split("__")[-1] for i in idx]
        print("\ntrusses (%d cylinders, %d spheres): per stage, closest moving body" % (len(seg), len(c)))
        bounds = stages + [(1e9, "end")]
        for (t0, s), (t1, _) in zip(bounds, bounds[1:]):
            best = None
            for r_ in js:
                if not r_ or not r_[0] or not t0 <= float(r_[0]) < t1:
                    continue
                q = [float(r_[i]) for i in ji]
                hit = AC.body_clearance(guard, q, c, r, lab)
                if hit and (best is None or hit[0] < best[0]):
                    best = hit + (float(r_[0]),)
            if best:
                print("  %-19s %7.2f-%7.2f  %+.4f m %s to %s (t=%.2f)" % ((s, t0, t1) + best))

    if "--detmap" in sys.argv:
        # the sequencer's approach_body_clearance replayed on the recorded
        # detections: per pick (view/coarse/fine), a FruitMap of depth-valid
        # detections (not within the gate of the pick's target, not already
        # within the margin of the arm when seen), checked with the trusses at
        # every joint sample; where would it have stopped, and on what?
        from visual_servo_control import approach_clearance as AC
        margin = float(sys.argv[sys.argv.index("--detmap") + 1])
        gate = 0.03
        targets = [np.array([float(v) for v in m.group(1).split()]) for m in
                   re.finditer(r"Coarse PBVS approach to \[\s*([-\d.e]+\s+[-\d.e]+\s+[-\d.e]+)\s*\]", log)]
        seg, names = AC.truss_cylinders(os.path.join(share, "models", "single_plant", "model.sdf"),
                                        r"_t\d+_(ped_collision|r\d+_visual)")
        seg[:, 0:3] -= off
        seg[:, 3:6] -= off
        tc, tr, ti = AC.segment_spheres(seg)
        tl = ["truss " + names[i].split("__")[-1] for i in ti]
        hd, det = table(x, "detections")
        dt_ = [(float(r[0]), np.array([float(v) for v in r[12:15]]), 0.5 * float(r[15]))
               for r in det if r and r[11] == "1"]
        jt = [(float(r[0]), [float(r[i]) for i in ji]) for r in js if r and r[0]]
        picks, k = [], -1
        for i, (t0, s) in enumerate(stages):
            if s == "coarse_approach":
                k += 1
                w0 = stages[i - 1][0] if i and stages[i - 1][1] == "view_acquisition" else t0
                w1 = next((tt for tt, ss in stages[i + 1:] if ss not in ("fine_approach",)), 1e9)
                picks.append((k, w0, w1))
        print("\ndetection-map replay, margin %.3f m, target gate %.2f m, %d truss spheres:"
              % (margin, gate, len(tc)))
        for k, w0, w1 in picks:
            if k >= len(targets):
                break
            tgt = targets[k]
            fm, rejected, trip = AC.FruitMap(gate), 0, None
            ev = sorted([(tt, 0, p_, r_) for tt, p_, r_ in dt_ if w0 <= tt < w1] +
                        [(tt, 1, q_, None) for tt, q_ in jt if w0 <= tt < w1], key=lambda e: (e[0], e[1]))
            q_now = None
            for tt, kind, a_, b_ in ev:
                if kind == 1:
                    q_now = a_
                    c, r_ = fm.neighbours(tgt, gate)
                    hit = AC.body_clearance(guard, q_now, np.vstack([c, tc]), np.r_[r_, tr],
                                            ["fruit"] * len(c) + tl)
                    if hit and hit[0] < margin:
                        trip = (tt, hit)
                        break
                elif np.linalg.norm(a_ - tgt) > gate:
                    if q_now is not None:
                        h0 = AC.body_clearance(guard, q_now, a_[None], np.array([b_]), ["d"])
                        if h0 and h0[0] < margin:
                            rejected += 1
                            continue
                    fm.add(a_, b_)
            if trip:
                tt, hit = trip
                gi = np.searchsorted(tg, tt, side="right") - 1
                c, _ = fm.neighbours(tgt, gate)
                real = ""
                if hit[2] == "fruit":
                    # nearest stored fruit to the tripping body: is a true fruit there?
                    pose_ = guard.transforms(q_now)
                    nb = min(c, key=lambda p_: np.linalg.norm(p_ - pose_[hit[1]][:3, 3]))
                    e_ = min((np.linalg.norm(nb - (gp - off)), f) for f, gp in gt[tg[gi]].items())
                    real = " -> a true fruit %s %.3f m from it" % (e_[1], e_[0]) if e_[0] < 0.03 else \
                        " -> NO true fruit within 3 cm (nearest %s at %.3f m)" % (e_[1], e_[0])
                print("  pick %d (%.1f-%.1f s): STOP at t=%.2f (%s): %s %.4f m from %s%s; %d detections "
                      "rejected as within the margin when seen"
                      % (k + 1, w0, w1, tt, stage_at(tt), hit[1], hit[0], hit[2], real, rejected))
            else:
                print("  pick %d (%.1f-%.1f s): no stop; %d fruit stored, %d detections rejected as "
                      "within the margin when seen" % (k + 1, w0, w1, len(fm.xyz), rejected))

    print("\nclosest approach of each fruit by any body over the whole run:")
    for f in sorted(near):
        m = min(near[f], key=lambda e: e[1])
        print("  %s %.4f m by %s at t=%.2f (%s)" % (f, m[1], m[2], m[0], stage_at(m[0])))


if __name__ == "__main__":
    main()
