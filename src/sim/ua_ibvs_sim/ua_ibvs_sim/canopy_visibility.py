"""Which fruit are on the canopy's OUTER SURFACE: visible, unoccluded, reachable.

    from ua_ibvs_sim import canopy_visibility as CV
    occ = CV.load_occluders(sdf_path)
    rep = CV.classify(sdf_path, anchors_path, sim_pkg, base_xyz)
    best = CV.best_outer_surface_base(sdf_path, anchors_path, sim_pkg)

WHY THIS EXISTS, AND WHAT IT ADDS TO D-54. `camera_reach.best_reach_fov_base`
scores a base pose on fruit that are BOTH inside the jaw's reach shell AND
inside the camera's home-pose frustum. A frustum test is a test of DIRECTION
only: it cannot tell a fruit hanging on the canopy's outer face from one behind
two trusses and a leaf, and a harvester reaches the first and not the second.
This module adds the third term -- LINE OF SIGHT -- and scores

    outer-surface = reachable AND in-frustum AND unoccluded

It does not replace D-54's objective; `outer_surface` is that objective with
occlusion added, and `reach_fov` remains selectable so a stored result can be
reproduced (D-56).

THE OCCLUDERS ARE THE MODEL'S OWN VISUALS, at the declared rest pose: every
mesh triangle, cylinder and sphere of every link, placed through the same
joint-chain resolver `anchor_attachment` uses for the anchors themselves, plus
the fruit spheres the crop will hang (a fruit occludes its neighbours). Nothing
here is a proxy or a bounding box: a leaf is its triangles.

WHAT IT IS NOT. The pedicel joints are sprung and relax under gravity, which
anchor_attachment measures as 16-33 mm of mostly tangential motion; this is the
SPAWN geometry, like every other static scene calculation here. And a fruit is
scored visible when the ray to its CENTRE is clear, not by how many of its
pixels survive -- `occlusion_meter` measures that live, and check_outer_surface
compares the two so the approximation is reported rather than assumed.
"""
import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

from ua_ibvs_sim import anchor_attachment as AA
from ua_ibvs_sim import camera_fk
from ua_ibvs_sim import camera_reach
from ua_ibvs_sim import gemini305 as G305

# The jaw's reach shell, from camera_reach so there is ONE copy (D-53).
R_MIN, R_MAX, DZ_ABS = camera_reach.R_MIN, camera_reach.R_MAX, camera_reach.DZ_ABS


def _dae_triangles(path):
    """(T, 3, 3) triangle vertices from a COLLADA file, in mesh coordinates."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return np.zeros((0, 3, 3))
    tag = lambda e: e.tag.split("}")[-1]                     # noqa: E731
    sources, verts_src, tris = {}, {}, []
    # <source id="S"><float_array id="S-array">: an <input> names the SOURCE,
    # so index by the source's id and not the array's, which is the id the
    # file mostly carries. Getting this wrong silently yields zero triangles.
    for e in root.iter():
        if tag(e) != "source" or not e.get("id"):
            continue
        fa = next((c for c in e.iter() if tag(c) == "float_array"), None)
        if fa is not None and fa.text:
            sources[e.get("id")] = np.fromstring(fa.text, sep=" ")
    for e in root.iter():
        if tag(e) == "vertices":
            inp = next((c for c in e if tag(c) == "input"), None)
            if inp is not None:
                verts_src[e.get("id")] = inp.get("source").lstrip("#")
    for e in root.iter():
        if tag(e) != "triangles":
            continue
        pos_off, stride, src_id = 0, 0, None
        offs = []
        for c in e:
            if tag(c) != "input":
                continue
            off = int(c.get("offset") or 0)
            offs.append(off)
            if c.get("semantic") == "VERTEX":
                pos_off = off
                src_id = verts_src.get(c.get("source").lstrip("#"),
                                       c.get("source").lstrip("#"))
        stride = (max(offs) + 1) if offs else 1
        p = next((c for c in e if tag(c) == "p"), None)
        if p is None or src_id is None or src_id not in sources:
            continue
        idx = np.fromstring(p.text, sep=" ", dtype=float).astype(int)
        if idx.size % stride:
            continue
        vi = idx.reshape(-1, stride)[:, pos_off]
        xyz = sources[src_id].reshape(-1, 3)
        if vi.max(initial=0) >= len(xyz) or vi.size % 3:
            continue
        tris.append(xyz[vi].reshape(-1, 3, 3))
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def _obj_triangles(path):
    """(T, 3, 3) triangle vertices from a Wavefront OBJ, fan-triangulated.

    single_plant's leaflets are .obj; without this the canopy of the bio bench
    scene loads as ZERO triangles and every fruit reads unoccluded, which is a
    silently optimistic answer rather than a wrong-looking one.
    """
    verts, tris = [], []
    try:
        fh = open(path)
    except OSError:
        return np.zeros((0, 3, 3))
    with fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    if not tris or not verts:
        return np.zeros((0, 3, 3))
    v = np.asarray(verts, float)
    f = np.asarray(tris, int)
    if f.max(initial=0) >= len(v):
        return np.zeros((0, 3, 3))
    return v[f]


def _mesh_triangles(path):
    """Triangles of a mesh asset, by extension. Unknown formats give none."""
    low = path.lower()
    if low.endswith(".dae"):
        return _dae_triangles(path)
    if low.endswith(".obj"):
        return _obj_triangles(path)
    return np.zeros((0, 3, 3))


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def load_occluders(sdf_path, mesh_root=None):
    """Every visual of every link, in WORLD coordinates.

    Returns {"tri": (T,3,3), "cyl": (C,7) as (p0, p1, radius), "sph": (S,4)}.
    Link poses come from anchor_attachment's resolver, so the occluders and the
    anchors are placed by the same chain.
    """
    txt = re.sub(r"<!--.*?-->", "", open(sdf_path).read(), flags=re.S)
    root = ET.fromstring(txt)
    W, _w, _l, model_root = AA.load_model(sdf_path)
    base = os.path.dirname(os.path.abspath(sdf_path))
    mesh_root = mesh_root or os.path.dirname(base)
    tri, cyl, sph = [], [], []
    for link in root.iter("link"):
        try:
            p_l, R_l = W(link.get("name"))
        except Exception:                                    # noqa: BLE001
            continue
        p_l = np.asarray(p_l, float) + np.asarray(model_root, float)
        R_l = np.asarray(R_l, float)
        for vis in link.findall("visual"):
            pe = vis.find("pose")
            if pe is not None:
                v = [float(x) for x in pe.text.split()]
                p_v, R_v = np.array(v[:3]), _rpy(*v[3:6])
            else:
                p_v, R_v = np.zeros(3), np.eye(3)
            R, p = R_l @ R_v, p_l + R_l @ p_v
            g = vis.find("geometry")
            if g is None:
                continue
            me, cy, sp = g.find("mesh"), g.find("cylinder"), g.find("sphere")
            if me is not None:
                uri = me.findtext("uri", "")
                rel = uri.split("://", 1)[-1]
                cand = [os.path.join(mesh_root, rel),
                        os.path.join(base, rel.split("/", 1)[-1])]
                path = next((c for c in cand if os.path.exists(c)), None)
                if path is None:
                    continue
                t = _mesh_triangles(path)
                if not len(t):
                    continue
                s = me.findtext("scale")
                if s:
                    t = t * np.array([float(x) for x in s.split()])
                tri.append(np.einsum("ij,tvj->tvi", R, t) + p)
            elif cy is not None:
                r = float(cy.findtext("radius"))
                h = float(cy.findtext("length"))
                axis = R @ np.array([0.0, 0.0, h / 2.0])
                cyl.append(np.concatenate([p - axis, p + axis, [r]]))
            elif sp is not None:
                sph.append(np.concatenate([p, [float(sp.findtext("radius"))]]))
    return {"tri": np.concatenate(tri) if tri else np.zeros((0, 3, 3)),
            "cyl": np.array(cyl) if cyl else np.zeros((0, 7)),
            "sph": np.array(sph) if sph else np.zeros((0, 4))}


def _hits_triangles(o, d, t_max, tri, eps=1e-9):
    """Any Moller-Trumbore hit in (skip, t_max) along ray o + t d? Vectorised."""
    if not len(tri):
        return False
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > eps
    if not ok.any():
        return False
    f = np.zeros_like(a)
    f[ok] = 1.0 / a[ok]
    s = o - v0
    u = f * np.einsum("ij,ij->i", s, h)
    ok &= (u >= 0.0) & (u <= 1.0)
    if not ok.any():
        return False
    q = np.cross(s, e1)
    v = f * (q @ d)
    ok &= (v >= 0.0) & (u + v <= 1.0)
    if not ok.any():
        return False
    t = f * np.einsum("ij,ij->i", e2, q)
    return bool((ok & (t > 0.0) & (t < t_max)).any())


def _hits_cylinders(o, d, t_max, cyl, pad=0.0):
    """Any finite-cylinder hit in (0, t_max)? Segment-segment distance test."""
    if not len(cyl):
        return False
    p0, p1, r = cyl[:, :3], cyl[:, 3:6], cyl[:, 6] + pad
    # closest approach between ray segment [o, o+t_max d] and each axis segment
    u = d * t_max
    v = p1 - p0
    w0 = o - p0
    a = float(u @ u)
    b = v @ u
    c = np.einsum("ij,ij->i", v, v)
    dd = w0 @ u
    e = np.einsum("ij,ij->i", w0, v)
    den = a * c - b * b
    sc = np.where(np.abs(den) < 1e-12, 0.0, (b * e - c * dd) / np.where(np.abs(den) < 1e-12, 1.0, den))
    tc = np.where(np.abs(den) < 1e-12, e / np.maximum(c, 1e-12), (a * e - b * dd) / np.where(np.abs(den) < 1e-12, 1.0, den))
    sc = np.clip(sc, 0.0, 1.0)
    tc = np.clip(tc, 0.0, 1.0)
    diff = w0 + sc[:, None] * u - tc[:, None] * v
    return bool((np.einsum("ij,ij->i", diff, diff) < r * r).any())


def _hits_spheres(o, d, t_max, sph, skip_centre=None, skip_r=0.0):
    if not len(sph):
        return False
    c, r = sph[:, :3], sph[:, 3]
    if skip_centre is not None:
        keep = np.linalg.norm(c - skip_centre, axis=1) > skip_r
        c, r = c[keep], r[keep]
        if not len(c):
            return False
    m = o - c
    b = m @ d
    cc = np.einsum("ij,ij->i", m, m) - r * r
    disc = b * b - cc
    ok = disc >= 0.0
    if not ok.any():
        return False
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    return bool((ok & (t > 0.0) & (t < t_max)).any())


def line_of_sight(cam, target, occ, own_radius, skip_m=0.02):
    """Is the segment cam -> target clear of canopy geometry?

    The last `own_radius + skip_m` before the target is NOT tested: a fruit's
    own surface and the pedicel it hangs from always intersect a ray to its
    centre, and calling that an occlusion would mark every fruit hidden.
    """
    v = target - cam
    dist = float(np.linalg.norm(v))
    if dist < 1e-6:
        return False
    d = v / dist
    t_max = dist - (own_radius + skip_m)
    if t_max <= 0.0:
        return True
    return not (_hits_triangles(cam, d, t_max, occ["tri"])
                or _hits_cylinders(cam, d, t_max, occ["cyl"])
                or _hits_spheres(cam, d, t_max, occ["sph"],
                                 skip_centre=target, skip_r=own_radius + skip_m))


def camera_at(sim_pkg, base_xyz, urdf=None, home_q=None):
    """(eye position, optical rotation) of the left imager at the home pose."""
    urdf = urdf if urdf is not None else camera_fk.render_urdf(sim_pkg)
    home_q = home_q if home_q is not None else camera_fk.default_home_q(sim_pkg)
    rel, _fwd, R = camera_fk.fk(urdf, "camera_left_optical_frame", home_q)
    return np.asarray(base_xyz, float) + rel, R


def classify(sdf_path, anchors_path, sim_pkg, base_xyz, occ=None, geo=None,
             fruit_radius_m=0.0225, urdf=None, home_q=None, anchors=None):
    """Per-fruit reachable / in_fov / unoccluded / outer at one base pose.

    `anchors` is `AA.anchor_world_positions`' result, passed in when a CALLER
    is sweeping many poses against one scene. It is pure hoisting and changes
    no result: the anchors depend on the plant, not on the pose being scored.
    MEASURED: that call re-parses the plant SDF and costs 0.782 s of this
    function's 0.982 s, so a search that scores 49 candidates spent 38 s
    re-reading a file that had not changed. Left optional so every existing
    caller is untouched.
    """
    occ = occ if occ is not None else load_occluders(sdf_path)
    geo = geo if geo is not None else G305.sim_geometry(G305.load())
    cam, R = camera_at(sim_pkg, base_xyz, urdf, home_q)
    half_h, half_v = camera_reach.fov_half_angles(geo["width"], geo["height"],
                                                  geo["hfov_rad"])
    base = np.asarray(base_xyz, float)
    # THE CROP OCCLUDES ITSELF. fruit_field hangs a fruit at (up to) every
    # anchor, and a fruit in front of another hides it exactly as a leaf does,
    # so the anchors enter the occluder set as spheres. line_of_sight drops the
    # ones at the target itself.
    if anchors is None:
        anchors = AA.anchor_world_positions(sdf_path, anchors_path)
    crop = np.array([list(p) + [fruit_radius_m] for _fid, (p, _a) in anchors.items()])
    occ = dict(occ, sph=(np.vstack([occ["sph"], crop]) if len(occ["sph"]) else crop))
    out = {}
    for fid, (p, _a) in anchors.items():
        p = np.asarray(p, float)
        local = R.T @ (p - cam)
        z = float(local[2])
        in_fov = bool(z > geo["min_range_m"] and z < geo["max_range_m"]
                      and abs(local[0] / z) < half_h and abs(local[1] / z) < half_v)
        rel = p - base
        reachable = bool(R_MIN <= math.hypot(rel[0], rel[1]) <= R_MAX
                         and abs(rel[2]) <= DZ_ABS)
        clear = line_of_sight(cam, p, occ, fruit_radius_m) if in_fov else False
        out[fid] = {"reachable": reachable, "in_fov": in_fov,
                    "unoccluded": clear, "outer": bool(reachable and in_fov and clear),
                    "range_m": z}
    return out


def counts(rep):
    k = lambda f: sum(1 for v in rep.values() if f(v))       # noqa: E731
    return {"n": len(rep),
            "reachable": k(lambda v: v["reachable"]),
            "in_fov": k(lambda v: v["in_fov"]),
            "visible": k(lambda v: v["in_fov"] and v["unoccluded"]),
            "reach_fov": k(lambda v: v["reachable"] and v["in_fov"]),
            "outer": k(lambda v: v["outer"])}


def _reach_fov_counts(pts, bases, cam_rel, camR, geo):
    """(n_poses,) count of anchors that are reachable AND in the frustum.

    Vectorised and occlusion-free, so it can sweep the whole grid; it is the
    UPPER BOUND the exact search below prunes on (outer <= reach_fov).
    """
    half_h, half_v = camera_reach.fov_half_angles(geo["width"], geo["height"],
                                                  geo["hfov_rad"])
    out = np.zeros(len(bases), int)
    for i, b in enumerate(bases):
        cam = b + cam_rel
        local = (pts - cam) @ camR
        z = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            in_fov = ((z > geo["min_range_m"]) & (z < geo["max_range_m"])
                      & (np.abs(local[:, 0] / z) < half_h)
                      & (np.abs(local[:, 1] / z) < half_v))
        rel = pts - b
        reach = ((np.hypot(rel[:, 0], rel[:, 1]) >= R_MIN)
                 & (np.hypot(rel[:, 0], rel[:, 1]) <= R_MAX)
                 & (np.abs(rel[:, 2]) <= DZ_ABS))
        out[i] = int((in_fov & reach).sum())
    return out


def best_outer_surface_base(sdf_path, anchors_path, sim_pkg, z_range=None,
                            xy_step=0.03, z_step=0.03, xy_margin=0.36,
                            refine_step=0.01, fruit_radius_m=0.0225,
                            progress=None):
    """(base_xyz, counts) maximising OUTER-SURFACE fruit. Exact, with pruning.

    Same two-stage shape as camera_reach.best_reach_fov_base -- coarse grid then
    a fine refine around the winner -- and the same tie-breaks, so the two
    objectives differ only in what they score. Ties go to the pose with more
    reachable fruit, then to the one nearest the crop centre in xy, because a
    coin-flip between equal scores would move the arm between runs.

    THE PRUNING IS EXACT, not a heuristic. Occlusion can only REMOVE fruit from
    the reachable-and-in-frustum set, so that cheap count is an upper bound on
    the expensive one. Poses are therefore visited in descending bound order and
    the sweep stops as soon as the bound drops to the best outer count already
    found: every unvisited pose is provably no better. Without it this search is
    ~36000 poses x 112 rays x 27000 triangles.
    """
    occ = load_occluders(sdf_path)
    geo = G305.sim_geometry(G305.load())
    urdf = camera_fk.render_urdf(sim_pkg)
    home_q = camera_fk.default_home_q(sim_pkg)
    pos = AA.anchor_world_positions(sdf_path, anchors_path)
    pts = np.array([p for _fid, (p, _a) in pos.items()], float)
    if not len(pts):
        raise RuntimeError("no anchors in %s" % anchors_path)
    if z_range is None:
        z_range = (float(pts[:, 2].min()) - 0.3, float(pts[:, 2].max()) + 0.3)
    centre = pts[:, :2].mean(axis=0)
    cam_rel, _f, camR = camera_fk.fk(urdf, "camera_left_optical_frame", home_q)
    cam_rel = np.asarray(cam_rel, float)

    def grid(lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, step_xy, step_z):
        xs = np.arange(lo_x, hi_x + 1e-9, step_xy)
        ys = np.arange(lo_y, hi_y + 1e-9, step_xy)
        zs = np.arange(lo_z, hi_z + 1e-9, step_z)
        return np.array([[x, y, z] for z in zs for x in xs for y in ys])

    def search(bases, best):
        bound = _reach_fov_counts(pts, bases, cam_rel, camR, geo)
        order = np.argsort(-bound)
        for n, i in enumerate(order):
            if bound[i] <= best[0][0]:
                break                       # provably cannot beat the incumbent
            b = bases[i]
            rep = classify(sdf_path, anchors_path, sim_pkg, b, occ=occ, geo=geo,
                           fruit_radius_m=fruit_radius_m, urdf=urdf, home_q=home_q)
            c = counts(rep)
            s = (c["outer"], c["reachable"],
                 -float(np.hypot(b[0] - centre[0], b[1] - centre[1])))
            if progress and n % 25 == 0:
                progress(n, len(bases), int(bound[i]), best[0][0])
            if s > best[0]:
                best = (s, np.asarray(b, float), c)
        return best

    best = ((-1, -1, -np.inf), None, None)
    best = search(grid(pts[:, 0].min() - xy_margin, pts[:, 0].max() + xy_margin,
                       pts[:, 1].min() - xy_margin, pts[:, 1].max() + xy_margin,
                       z_range[0], z_range[1], xy_step, z_step), best)
    if best[1] is None:
        raise RuntimeError("no candidate base pose scored")
    b0 = best[1]
    best = search(grid(b0[0] - xy_step, b0[0] + xy_step,
                       b0[1] - xy_step, b0[1] + xy_step,
                       b0[2] - z_step, b0[2] + z_step,
                       refine_step, refine_step), best)
    return tuple(float(x) for x in best[1]), best[2]
