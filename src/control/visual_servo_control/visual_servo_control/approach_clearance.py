"""Arm-body clearance to neighbouring fruit and trusses during the approach
(user decision 2026-10-28, A+B checkpoint item 5).

The contact guard protects the fingers only: it reads their load cells.
MEASURED plantfix pp_a4 pick 4 (scripts/plantfix/arm_clearance.py): the WRIST,
12 mm from a neighbouring fruit (fruit_05) at the end of the coarse leg, ran
into it during the fine leg (-4.1 mm) and that fruit's pedicel broke
(envelope 1.014) with no finger near it.

Here every MOVING collision body of the arm (search_motion.CollisionGuard's
own URDF primitives, posed by its FK) is measured against spheres:
  - the neighbouring fruit the detector reported: centres in base_link (the
    detector moves its surface point to the centre along the ray) and half
    their measured diameter, merged by distance (FruitMap);
  - the scene's trusses: the plant SDF's cylinders whose name matches a
    pattern, each sampled into covering spheres.
"""
import re
import xml.etree.ElementTree as ET

import numpy as np


def dist_to_shape(P, T, ext, cyl, sphere):
    """Signed distances from points P (N, 3) to one collision primitive posed
    by T: a box (half extents), a cylinder (radius, radius, half length) or a
    sphere (radius). Negative inside."""
    Q = (np.asarray(P, float) - T[:3, 3]) @ T[:3, :3]
    if sphere:
        return np.linalg.norm(Q, axis=1) - ext[0]
    if cyl:
        dr = np.hypot(Q[:, 0], Q[:, 1]) - ext[0]
        dz = np.abs(Q[:, 2]) - ext[2]
        return (np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
                + np.minimum(np.maximum(dr, dz), 0.0))
    o = np.abs(Q) - np.asarray(ext, float)
    return np.linalg.norm(np.maximum(o, 0.0), axis=1) + np.minimum(o.max(axis=1), 0.0)


def truss_cylinders(scene_sdf, pattern):
    """(N, 7) world segments [a, b, r] of the scene's cylinders (collision or
    visual) whose element name matches `pattern`, posed as
    search_motion.load_scene poses them for the active search's guard; and
    their names. Visuals count: single_plant's rachis, which carries the
    fruit, is visual only (p00_tNN_rNN_visual), though a real arm meets it."""
    from ua_ibvs_sim import anchor_attachment as AA
    from ua_ibvs_sim import canopy_visibility as CV
    root = ET.fromstring(re.sub(r"<!--.*?-->", "", open(scene_sdf).read(), flags=re.S))
    W, _, _, model_root = AA.load_model(scene_sdf)
    seg, names = [], []
    for link in root.iter("link"):
        p_link, R_link = W(link.get("name"))
        for col in link.findall("collision") + link.findall("visual"):
            cyl = col.find("geometry/cylinder")
            if cyl is None or not re.search(pattern, col.get("name", "")):
                continue
            v = np.fromstring(col.findtext("pose", "0 0 0 0 0 0"), sep=" ")
            p = np.asarray(p_link) + np.asarray(model_root) + np.asarray(R_link) @ v[:3]
            axis = (np.asarray(R_link) @ CV._rpy(*v[3:])
                    @ np.array([0.0, 0.0, float(cyl.findtext("length")) / 2.0]))
            seg.append(np.r_[p - axis, p + axis, float(cyl.findtext("radius"))])
            names.append(col.get("name"))
    return np.array(seg, float).reshape(-1, 7), names


def segment_spheres(seg):
    """Cover each segment [a, b, r] with spheres: n = ceil(L / r) pieces, one
    sphere per piece of radius sqrt(r^2 + (L / 2n)^2), so the covering is
    never thinner than the cylinder. Returns (centres (M, 3), radii (M,),
    index of the segment each came from)."""
    c, r, idx = [], [], []
    for i, (ax, ay, az, bx, by, bz, rad) in enumerate(np.asarray(seg, float)):
        a, b = np.array([ax, ay, az]), np.array([bx, by, bz])
        L = float(np.linalg.norm(b - a))
        n = max(1, int(np.ceil(L / max(rad, 1e-6))))
        for k in range(n):
            c.append(a + (k + 0.5) / n * (b - a))
            r.append(float(np.hypot(rad, L / (2.0 * n))))
            idx.append(i)
    return np.array(c, float).reshape(-1, 3), np.array(r, float), np.array(idx, int)


class FruitMap:
    """Fruit the detector has reported, in base_link: a detection within
    merge_m of a stored fruit replaces it (the latest position and size);
    anything else is a new fruit."""

    def __init__(self, merge_m):
        self.merge_m = float(merge_m)
        self.clear()

    def clear(self):
        self.xyz = np.zeros((0, 3))
        self.r = np.zeros(0)

    def add(self, xyz, r):
        xyz = np.asarray(xyz, float)
        if not np.all(np.isfinite(xyz)) or not np.isfinite(r) or r <= 0.0:
            return
        if len(self.xyz):
            d = np.linalg.norm(self.xyz - xyz, axis=1)
            i = int(np.argmin(d))
            if d[i] <= self.merge_m:
                self.xyz[i], self.r[i] = xyz, float(r)
                return
        self.xyz = np.vstack([self.xyz, xyz])
        self.r = np.r_[self.r, float(r)]

    def neighbours(self, target_xyz, gate_m):
        """The stored fruit except the target: centres farther than gate_m
        from target_xyz."""
        if not len(self.xyz):
            return self.xyz, self.r
        keep = np.linalg.norm(self.xyz - np.asarray(target_xyz, float), axis=1) > gate_m
        return self.xyz[keep], self.r[keep]


def body_clearance(guard, q, centres, radii, labels):
    """Smallest surface clearance between the arm's MOVING collision bodies
    (guard.shapes not rigidly fixed to base_link) at joint pose q and the
    obstacle spheres (base_link). Returns (clearance m, body, label), or None
    with no obstacles."""
    if not len(centres):
        return None
    centres, radii = np.asarray(centres, float), np.asarray(radii, float)
    poses = guard.transforms(q)
    best = None
    for name, T, ext, cyl, sphere in guard.shapes:
        if guard.groups.get(name) == "base_link":
            continue
        d = dist_to_shape(centres, poses[name] @ T, ext, cyl, sphere) - radii
        i = int(np.argmin(d))
        if best is None or d[i] < best[0]:
            best = (float(d[i]), name, labels[i])
    return best
