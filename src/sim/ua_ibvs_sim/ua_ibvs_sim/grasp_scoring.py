"""Ground-truth grasp scoring: pure functions behind grasp_scorer.

SCORING ONLY. The sequencer decides from sensors (visual_servo_control.
grasp_check); this module judges the same grasp against the simulator's poses
and its verdict is logged beside the sensor verdict, never fed back
(user decision 2026-10-29, readiness plan T1.1/T1.7).

It replaces the sequencer's former in-loop verification, which had two
independent faults (Report_results/T0/defects_confirmed.md #1, #15):
  - the expected identity was a detector track number compared with simulator
    fruit names, so it could never match;
  - with grasp_verification_fix:=false the "before" snapshot was taken at the
    same instant as "after", so no fruit could ever have moved.
Here the target is mapped to a fruit by position, and "before" is taken when
the advance starts.
"""
import math

import numpy as np


def map_target(target_world, fruit_world):
    """(name, distance_m) of the fruit nearest the target point, or (None, inf)."""
    if not fruit_world:
        return None, float("inf")
    t = np.asarray(target_world, float)
    name = min(fruit_world, key=lambda n: np.linalg.norm(np.asarray(fruit_world[n]) - t))
    return name, float(np.linalg.norm(np.asarray(fruit_world[name]) - t))


def grip_force_vs_bruise(peak_pad_N, spec, safe_grip_N):
    """Peak pad force of one grasp against the fruit's bruise force (T2.4).

    spec: the fruit's /fruit/specs entry (stage, F_crush_N = the stage's
    bioyield_N x the cultivar's E_scale, tomato_biophysics.yaml);
    safe_grip_N: contact.safe_grip_force_N (6.0 N).
    """
    out = {"peak_pad_force_N": None if peak_pad_N is None else round(peak_pad_N, 3),
           "safe_grip_force_N": safe_grip_N,
           "below_safe_grip": None if peak_pad_N is None else bool(peak_pad_N < safe_grip_N),
           "stage": spec.get("stage") if spec else None,
           "F_crush_N": spec.get("F_crush_N") if spec else None,
           "bruise_margin": None}
    if peak_pad_N and spec and spec.get("F_crush_N"):
        out["bruise_margin"] = round(float(spec["F_crush_N"]) / peak_pad_N, 2)
    return out


def sustained_peak(samples, window_s=0.1):
    """Peak of the rolling median over window_s of (t, force) samples.

    The raw peak counts single-sample impulses; MEASURED (T3/S36_place_seed2):
    one 9.65 N sample 18 ms after the pedicel broke, the fruit snapping into
    the pad on the pedicel's stored energy, against a steady 5.2 N grip. Both
    are reported: the impulse is real contact, the sustained value is the grip.
    """
    if not samples:
        return None
    ts = np.array([t for t, _ in samples])
    fs = np.array([f for _, f in samples])
    best = None
    for i, t in enumerate(ts):
        w = fs[(ts > t - window_s) & (ts <= t)]
        m = float(np.median(w))
        best = m if best is None else max(best, m)
    return best


def score_grasp(before, after, jaw_world, target_name, success_move_m,
                grasp_radius_m, collateral_m, detached, off_plant=()):
    """Judge one grasp from two pose snapshots (world frame, metres).

    before: {fruit: xyz} when the advance started
    after:  {fruit: xyz} after the detach retreat
    detached: fruit whose pedicel broke between the two snapshots (the
              abscission node's events)
    off_plant: fruit whose pedicel broke BEFORE this grasp started. They are
              loose (dropped, rolling on the floor) and are neither picked nor
              collateral of this grasp (MEASURED, T3/S35_bend_seed2: a fruit
              dropped by grasp 1 rolled 12.6 m and was booked as grasp 2's
              collateral).
    A fruit is PICKED when it DETACHED, moved more than success_move_m AND lies
    within grasp_radius_m of the jaw centre afterwards. The detachment term was
    added on 2026-10-29 (user decision): the sequencer's former moved-and-near
    rule scored a fruit that was pushed 25.9 mm but still hung from the plant as
    picked (Report_results/T1/T1.1_integration.md, grasp 2).
    verified = the TARGET was picked. Collateral = any other fruit that moved
    more than collateral_m.
    """
    jaw = np.asarray(jaw_world, float)
    moved = {k: float(np.linalg.norm(np.asarray(after[k]) - np.asarray(before[k])))
             for k in before if k in after and k not in set(off_plant)}
    held = {k: float(np.linalg.norm(np.asarray(after[k]) - jaw)) for k in moved}
    picked = sorted((k for k in moved if k in detached and moved[k] > success_move_m
                     and held[k] <= grasp_radius_m), key=held.get)
    collateral = sorted(k for k in moved if k != target_name and moved[k] > collateral_m)
    return {
        "target": target_name,
        "verified": target_name is not None and target_name in picked,
        "picked": picked,
        "detached": sorted(detached),
        "target_detached": target_name in detached,
        "target_moved_m": moved.get(target_name),
        "target_to_jaw_m": held.get(target_name),
        "collateral": {k: round(moved[k], 4) for k in collateral},
        "missing_after": sorted(k for k in before if k not in after),
        "off_plant_before": sorted(off_plant),
        "thresholds": {"success_move_m": success_move_m, "grasp_radius_m": grasp_radius_m,
                       "collateral_m": collateral_m},
    }


def episode_detachments(breaks, targets):
    """Every pedicel break of the episode, split by whether the fruit was a
    grasp target. A break outside every grasp window (between grasps, during a
    retreat or the place) is booked by no grasp record; MEASURED
    (T3/S37_place_seed2): fruit_05, grasp 2's target, broke after that failed
    grasp's window and before grasp 3 -- a fruit lost to the floor that no
    grasp record showed. A non-target break there would be unbooked collateral.

    breaks: [(t_sim, fruit)]; targets: names the grasps were mapped to.
    """
    targets = set(targets)
    first = {}
    for t, f in breaks:
        first.setdefault(f, t)
    rows = sorted(first.items(), key=lambda kv: kv[1])
    return {"breaks": [{"t": t, "fruit": f} for f, t in rows],
            "target_breaks": [f for f, _ in rows if f in targets],
            "other_breaks": [f for f, _ in rows if f not in targets]}


def score_handoff(rec, fruit_base, radius_by_name=None):
    """Range the servo believed at the hand-off vs ground truth (T3.1, H1).

    rec: the servo's ~/handoff record (camera pose in base_link, K, the
         target pixel, Z_radius_m from equation (3), Z_depth_m if depth was valid)
    fruit_base: {name: (x, y, z)} fruit centres in base_link (ground truth)
    The target is the fruit in front of the camera whose projection is nearest
    the servo's target pixel. Errors are signed estimate - truth, on the
    optical axis (+ = the servo believed the fruit farther than it was).
    """
    R_opt = np.asarray(rec["cam_R_base"], float)
    p_cam = np.asarray(rec["cam_p_base"], float)
    best = None
    for name, p in fruit_base.items():
        c = R_opt.T @ (np.asarray(p, float) - p_cam)
        if c[2] <= 1e-3:
            continue
        u = rec["cx"] + rec["fx"] * c[0] / c[2]
        v = rec["cy"] + rec["fy"] * c[1] / c[2]
        d_px = float(np.hypot(u - rec["u"], v - rec["v"]))
        if best is None or d_px < best[1]:
            best = (name, d_px, float(c[2]))
    out = {"event": rec.get("event"), "t": rec.get("t"), "node": rec.get("node"),
           "radius_hold": rec.get("radius_hold"), "R_used_m": rec.get("R_used_m"),
           "R_prior_m": rec.get("R_prior_m"), "target": None}
    if best is None:
        out["why"] = "no fruit in front of the camera"
        return out
    name, d_px, z_true = best
    out.update(target=name, target_pixel_dist_px=d_px, Z_true_m=z_true)
    for key in ("Z_radius_m", "Z_depth_m"):
        z = rec.get(key)
        out[key.replace("Z_", "err_")] = None if z is None else float(z) - z_true
    r_true = (radius_by_name or {}).get(name)
    out["R_true_m"] = r_true
    out["R_used_err_m"] = None if r_true is None else float(rec["R_used_m"]) - r_true
    hold = rec.get("hold") or {}
    out["R_hat_m"] = hold.get("R_hat_m")
    out["hold_n"] = hold.get("n")
    return out


def crate_interior(sdf_text, walls_link="walls", floor_link="floor"):
    """The crate's interior in its own frame, DERIVED from its SDF (T3.7).

    Inner half-extent per axis = min over the walls normal to it of
    |wall offset| - thickness/2; floor top = floor box top; rim = wall top.
    Returns dict(half_x, half_y, z_floor, z_rim).
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(sdf_text)

    def boxes(link_name):
        link = next(l for l in root.iter("link") if l.get("name") == link_name)
        for c in link.iter("collision"):
            pose = [float(v) for v in (c.findtext("pose") or "0 0 0 0 0 0").split()]
            size = [float(v) for v in c.find("geometry/box/size").text.split()]
            yield pose, size
    half = {0: [], 1: []}
    rim = []
    for pose, size in boxes(walls_link):
        axis = 0 if size[0] < size[1] else 1          # the thin side is the wall normal
        half[axis].append(abs(pose[axis]) - 0.5 * size[axis])
        rim.append(pose[2] + 0.5 * size[2])
    fl = [pose[2] + 0.5 * size[2] for pose, size in boxes(floor_link)]
    return {"half_x": min(half[0]), "half_y": min(half[1]),
            "z_floor": max(fl), "z_rim": max(rim)}


def base_bucket_interior(urdf_text, link="bucket_link", walls_prefix="bucket_wall_"):
    """The base-mounted bucket's interior in bucket_link's frame, DERIVED from
    the robot description (D-79), in crate_interior's form.

    Floor top = the floor cylinder's top; each wall's inner face = |offset|
    along its normal - thickness/2 (the wall box is long in x before its yaw;
    a yaw of +/- pi/2 turns its normal from y to x); rim = wall top. The wall
    links are fixed to bucket_link at the origin (potato_arm_gazebo.xacro).
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(urdf_text)
    links = {l.get("name"): l for l in root.iter("link")}
    floor = links[link].find("collision")
    fz = float(floor.find("origin").get("xyz").split()[2])
    cyl = floor.find("geometry/cylinder")
    fl = (float(cyl.get("length")) if cyl is not None
          else float(floor.find("geometry/box").get("size").split()[2]))
    half = {0: [], 1: []}
    rim = []
    for name, l in links.items():
        if not name.startswith(walls_prefix):
            continue
        c = l.find("collision")
        xyz = [float(v) for v in c.find("origin").get("xyz").split()]
        rpy = [float(v) for v in (c.find("origin").get("rpy") or "0 0 0").split()]
        size = [float(v) for v in c.find("geometry/box").get("size").split()]
        turned = abs(abs(rpy[2]) - math.pi / 2) < 1e-3
        axis = 0 if turned else 1
        half[axis].append(abs(xyz[axis]) - 0.5 * size[1])
        rim.append(xyz[2] + 0.5 * size[2])
    return {"half_x": min(half[0]), "half_y": min(half[1]),
            "z_floor": fz + 0.5 * fl, "z_rim": max(rim)}


def base_bucket_mount(urdf_text, joint="base_to_bucket"):
    """(parent link, xyz, yaw) of the bucket's fixed mount, from the robot
    description (D-79): the pose stream carries model poses and the fruit,
    not robot links, so bucket_link's world pose is base_link's plus this."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(urdf_text)
    j = next(j for j in root.iter("joint") if j.get("name") == joint)
    o = j.find("origin")
    xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
    return j.find("parent").get("link"), xyz, rpy[2]


def score_placement(fruit_world, crate_pos, crate_yaw, interior):
    """Is the released fruit's centre inside the crate (T3.7, scoring only)?

    Inside = within the interior footprint and between the floor and the rim
    (a fruit resting on the floor has its centre one radius above it).
    Margins are signed: positive = inside by that much.
    """
    d = np.asarray(fruit_world, float) - np.asarray(crate_pos, float)
    c, s = math.cos(crate_yaw), math.sin(crate_yaw)
    x, y, z = c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]
    m = {"x": interior["half_x"] - abs(x), "y": interior["half_y"] - abs(y),
         "floor": z - interior["z_floor"], "rim": interior["z_rim"] - z}
    return {"inside": all(v >= 0 for v in m.values()), "crate_xyz": [x, y, z],
            "margins_m": m}


def free_at(dists, radius_m):
    """D-100 (b): first time the released fruit is FREE of the jaw, or None.

    dists: [(t, |fruit - jaw|), ...] from the release on, in time order. Free
    = the jaw-fruit distance has grown by more than one fruit radius over its
    value at the release: the fruit has left the space it occupied between
    the pads. A fruit still welded keeps a rigid offset and is never free.
    MEASURED D-99 (mod4 seed 3): 0.0115 m in the jaw for 0.77 s, then 0.053 m."""
    if not dists:
        return None
    d0 = dists[0][1]
    for t, d in dists:
        if d - d0 > radius_m:
            return t
    return None


def settled_at(samples, window_s, tol_m):
    """D-98: first time t at which the fruit has stayed within tol_m of its
    position at t over the preceding window_s, or None.

    samples: [(t, (x, y, z)), ...] in time order. "Settled" is judged by the
    largest displacement over the window, so a fruit still rolling slowly
    (speed above tol_m / window_s) or bouncing is not settled."""
    for i, (t, p) in enumerate(samples):
        if t - samples[0][0] < window_s:
            continue
        win = [q for tq, q in samples[:i + 1] if tq >= t - window_s]
        if max(math.dist(q, p) for q in win) <= tol_m:
            return t
    return None

