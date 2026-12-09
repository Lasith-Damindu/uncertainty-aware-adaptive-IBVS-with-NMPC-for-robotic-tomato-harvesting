#!/usr/bin/env python3
"""Generate models/tomato_plant_aoc from the vendored aoc_tomato_farm mesh.

DO NOT EDIT models/tomato_plant_aoc/model.sdf BY HAND -- re-run this script.
Same convention as scripts/make_single_plant.py, and for the same reason: the
pedicel chains below are COPIED VERBATIM out of models/single_plant/model.sdf,
so a hand edit here silently forks the compliant-pedicel model that
config/single_plant.yaml, abscission_node.py and docs/MATH_SPEC.md all describe.

WHAT THIS MODEL IS
==================
The BODY is real geometry: meshes/tomato_plant.dae, vendored from
aoc_tomato_farm (see models/tomato_plant_aoc/SOURCE.txt). The FRUIT are not --
that asset contains no fruit geometry at all, only Branch/Leaf/Blossom parts.
So this model keeps the existing crop machinery unchanged: fruit stay separate
`tomato_fruit` models spawned by fruit_field onto anchor links, held by
DetachableJoint, released by abscission_node.

THE SPRING IS PRESERVED; THE ROOT POSITION IS NOT. Every `pj1`/`pj2` (truss
spring) and `abscission_x`/`abscission_y` (breakaway) joint is copied out of
single_plant with its <spring_stiffness>, <damping>, <limit> and
<implicit_spring_damper> untouched -- the mechanics are cultivar-derived and
have nothing to do with which body the pedicel is bolted to. The `pj1` POSE is
different: see D-46. The anchor links keep their single_plant names
(p00_tNN_fMM_ped2), so config/fruit_anchors_aoc.yaml is a strict SUBSET of
config/fruit_anchors.yaml -- same ids, same offsets, same radii, same
ripeness. Nothing downstream has to learn a new naming convention.

WHICH TRUSSES, AND WHY IT IS DERIVED, NOT LISTED (D-46)
=========================================================
single_plant carries 8 trusses. Earlier revisions of this script hard-coded
"trusses t00..t03" here and copied their `pj1` pose out of single_plant
verbatim -- onto a body that has no rachis, no peduncle and no internode
cylinder for them to sit on. MEASURED (D-44): the ten roots landed 15.5 ..
109.7 mm from the nearest woody surface, median 82.0 mm. That is the exact
"anchor radius copied from another plant's joint poses" failure class the development notes
names, and a hard-coded truss list is the same disease one level up: it says
which trusses are close enough to the mesh without ever measuring it.

What is actually true is measured below, against THIS run's scaled
`Branch1_001-mesh` (the woody part of meshes/tomato_plant.dae), not asserted:
for every truss in single_plant's own 8, every one of its fruit sites' pj1
position (still single_plant's, at this point) is checked against the nearest
point on that mesh. A truss is KEPT only if every one of its sites is within
`MAX_PRE_SNAP_MM` -- close enough that moving the root onto the mesh surface is
a correction of the same order as single_plant's own rachis radius, not a
relocation onto whichever part of the mesh happened to be nearest. The kept
sites then have their `pj1` pose REPLACED with that nearest point (position)
and an outward-normal frame (orientation) -- derived from `Branch1_001-mesh`,
not copied from single_plant. See `_closest_point_on_mesh` and D-46.

Because that measurement, not a truss letter, is what decides inclusion, the
kept set can and does change if the mesh, the scale or the tolerance changes.
It is printed every run (`TRUSSES kept ...`), never written down here.

THE REACH COUNT IS NOT WRITTEN DOWN HERE EITHER. It used to say "All SIX",
which was measured on the 56-anchor cocktail plant and was 2 by the time
anyone read it; the same sentence in config/single_plant.yaml said 4. A number
that changes whenever the crop is regenerated does not belong in prose, so
this script DERIVES and PRINTS it on every run via
ua_ibvs_sim.anchor_attachment.reach_report, which also flags anchors sitting
within 1 mm of a gate boundary rather than rounding them silently in or out.
See D-41 and D-44.

`ros2 run ua_ibvs_sim check_anchor_attachment` is run at the end of this script
(the `ATTACH` line) and must say PASS. If it does not, the anchors it just
wrote are not attached to anything and no controller result should be measured
on this scene -- exactly the state D-44 recorded and this script now fixes.
"""
import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)
from ua_ibvs_sim.anchor_attachment import _rpy_from_R  # noqa: E402
MODEL = os.path.join(PKG, "models", "tomato_plant_aoc")
MODEL_OUT = MODEL              # --out-model; the mesh parts always stay in MODEL
SRC_DAE = os.path.join(MODEL, "meshes", "tomato_plant.dae")
SINGLE = os.path.join(PKG, "models", "single_plant", "model.sdf")
ANCHORS_IN = os.path.join(PKG, "config", "fruit_anchors.yaml")
ANCHORS_OUT = os.path.join(PKG, "config", "fruit_anchors_aoc.yaml")
#: Same file derive_pedicel_meta.py reads -- one source for cultivar biology.
BIO = os.path.normpath(os.path.join(
    PKG, "..", "tomato_plantation_description", "config", "tomato_biophysics.yaml"))

NS = "http://www.collada.org/2005/11/COLLADASchema"
ET.register_namespace("", NS)
C = "{%s}" % NS

#: How close a truss's single_plant `pj1` positions must sit to the vendored
#: Branch1 mesh to be KEPT (see the header's "WHICH TRUSSES" section) and how
#: close the snapped position must land afterwards to count as attached.
#:
#: MEASURED at TARGET_HEIGHT_M below, against Branch1_001-mesh: t00-t04's worst
#: site is 145.6 mm out; t05's BEST site is 187.1 mm out, 41.5 mm past t04's
#: worst. That gap, not a round number, sets the line -- 150 mm keeps every
#: truss whose sites are a mesh/scaffold correspondence problem (the aoc mesh
#: has no rachis, so even a genuinely-attached site reads tens of mm, same
#: order as D-44's "0.6 to 4.0 fruit radii") and drops every truss that would
#: be relocated onto an unrelated part of the mesh. See D-46.
MAX_PRE_SNAP_MM = 150.0

#: D-47 defaults for the freestanding "single fruit" crop -- individually
#: hung fruit sampled straight off Branch1_001-mesh, not copied from any
#: single_plant truss (there are none to copy: single_plant only carries
#: truss-clustered fruit, D-38). Overridable on the command line so a sweep
#: can vary density without editing source.
NUM_SINGLE_FRUIT_DEFAULT = 100
SINGLE_FRUIT_SEED_DEFAULT = 0

#: Minimum SURFACE-to-surface clearance between any two fruit (new-new or
#: new-existing), millimetres. Two touching or overlapping fruit spheres is
#: the interpenetration failure D-43 measured and capped `fruits_per_truss`
#: at 3 to avoid (tightest gap at cap 3: +19.7 mm; at cap 4: -0.8 mm, i.e.
#: already overlapping). 5 mm keeps a comparable safety margin while sampling
#: over a much larger area than one truss's rachis, so it does not need to be
#: anywhere near as conservative.
MIN_FRUIT_CLEARANCE_MM = 5.0

#: Root pose, INHERITED from single_plant's baked world_joint and deliberately
#: identical: config/fruit_anchors*.yaml offsets are relative to it, the crate
#: pose and the camera framing were placed against it, and
#: config/single_plant.yaml scene.plant_root_pose records it. Moving the plant
#: means regenerating, not editing a world file. See single_plant.yaml.
ROOT_POSE = (0.403, -0.031, 0.038)

#: Target plant height, metres.
#:
#: source: docs/crop_model_refs.md section 2 -- "A fruiting greenhouse tomato is
#: 1.5-2.0 m". Previously 1.750, that band's midpoint; now 2.000, its upper
#: end, taken deliberately rather than kept at the midpoint (D-46): at 1.750
#: the mesh's canopy tops out at world z 1.708 and truss t04 (single_plant z
#: 1.810-1.882) sits 126-205 mm off the nearest mesh point -- past
#: MAX_PRE_SNAP_MM, so it is dropped. At 2.000 the canopy reaches z 1.952 and
#: t04's worst site is 59.1 mm out, comfortably inside the corridor kept
#: trusses already sit in. Both heights are within the sourced 1.5-2.0 m band;
#: this end of it is what buys a real, mesh-supported fifth truss instead of
#: an asserted one. t05 (z 2.014-2.086) stays out at either height -- 187 mm at
#: 2.000 m, clean past the line. The mesh is 1.3876 m tall natively (MEASURED
#: off the COLLADA vertex data, see SOURCE.txt), so the uniform scale is
#: 2.000 / 1.3876 = 1.44134.
#:
#: The scale is UNIFORM, so canopy width follows: native 0.807 m across becomes
#: 1.163 m. That is wide for one free-standing plant -- real high-wire crops run
#: 0.5 m in-row and merge into a canopy wall rather than standing as separate
#: spheres -- and it is accepted here rather than corrected by a non-uniform
#: squash, because a non-uniform scale would distort every leaf and internode
#: the asset was modelled with. Recorded, not hidden.
TARGET_HEIGHT_M = 2.000

#: part name in the COLLADA visual scene -> (texture, fallback ambient/diffuse)
#:
#: The asset has NO library_materials and NO bind_material, so this binding is
#: AUTHORED from the node names, not read from the file (SOURCE.txt).
#:
#: The fallback colours matter: Fortress renders a visual near-white and
#: SILENTLY when it cannot find a map. White foliage would move the HSV
#: background tomato_detector is tuned against, so every part also carries an
#: inline ambient/diffuse in its own natural band as a floor.
#:
#: MEASURED against the detector's red gate ((h<=12 or h>=168) and s>=110 and
#: v>=25, tomato_detector/params.py defaults): the worst texture is AG15brn1 at
#: 0.006% of opaque pixels, leaves sit at median hue 39-40, blossoms 22-35.
#: None of this asset can generate a false ripe-fruit blob.
PARTS = (
    # node       geometry id           texture         ambient            diffuse
    ("Branch1",  "Branch1_001-mesh",   "AG15brn1.png", "0.10 0.09 0.05", "0.34 0.29 0.17"),
    ("Leaf1",    "Branch1_003-mesh",   "AG15lef1.png", "0.06 0.11 0.04", "0.22 0.38 0.14"),
    ("Leaf2",    "Branch1_002-mesh",   "AG15lef2.png", "0.06 0.11 0.04", "0.22 0.38 0.14"),
    ("Blossom1", "Branch1_005-mesh",   "AG15blo1.png", "0.16 0.14 0.04", "0.52 0.46 0.13"),
    ("Blossom2", "Branch1-mesh",       "AG15blo2.png", "0.16 0.14 0.04", "0.52 0.46 0.13"),
    ("Blossom3", "Branch1_004-mesh",   "AG15blo3.png", "0.12 0.12 0.05", "0.40 0.38 0.17"),
)


def load_geometries():
    """Return {geometry_id: (element, Nx3 positions)} from the vendored DAE."""
    root = ET.parse(SRC_DAE).getroot()
    out = {}
    for g in root.find(C + "library_geometries"):
        mesh = g.find(C + "mesh")
        pid = mesh.find(C + "vertices").find(C + "input").get("source").lstrip("#")
        pos = None
        for s in mesh.findall(C + "source"):
            if s.get("id") == pid:
                pos = np.fromstring(s.find(C + "float_array").text, sep=" ").reshape(-1, 3)
        out[g.get("id")] = (g, pos)
    return root, out


def split_dae(root, geoms):
    """Write one single-geometry DAE per part into meshes/parts/.

    The alternative is <mesh><submesh><name>, but ign-common's ColladaLoader
    names submeshes off the COLLADA <geometry> element and a name that does not
    match produces an EMPTY visual with no warning -- the same failure class as
    the .material trap in the development notes. Splitting removes the guess.
    """
    outdir = os.path.join(MODEL, "meshes", "parts")
    os.makedirs(outdir, exist_ok=True)
    asset = root.find(C + "asset")
    written = []
    for node, gid, _tex, _a, _d in PARTS:
        col = ET.Element(C + "COLLADA", {"version": "1.4.1"})
        col.append(asset)
        libg = ET.SubElement(col, C + "library_geometries")
        libg.append(geoms[gid][0])
        libv = ET.SubElement(col, C + "library_visual_scenes")
        sc = ET.SubElement(libv, C + "visual_scene", {"id": "Scene", "name": "Scene"})
        nd = ET.SubElement(sc, C + "node", {"id": node, "name": node, "type": "NODE"})
        ET.SubElement(nd, C + "matrix", {"sid": "transform"}).text = (
            "1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1")
        ET.SubElement(nd, C + "instance_geometry", {"url": "#" + gid})
        s = ET.SubElement(col, C + "scene")
        ET.SubElement(s, C + "instance_visual_scene", {"url": "#Scene"})
        p = os.path.join(outdir, node + ".dae")
        ET.ElementTree(col).write(p, xml_declaration=True, encoding="utf-8")
        written.append((node, p, os.path.getsize(p), len(geoms[gid][1])))
    return written


def _triangle_indices(g_element):
    """Nx3 vertex-index array from a COLLADA <geometry> element's <triangles>.

    `load_geometries` only reads the vertex positions (all it needed until
    now); truss selection and snapping need the actual faces to project a
    point onto the mesh SURFACE rather than its nearest vertex.
    """
    tris = g_element.find(C + "mesh").find(C + "triangles")
    inputs = list(tris.findall(C + "input"))
    voff = [int(i.get("offset")) for i in inputs if i.get("semantic") == "VERTEX"][0]
    n = len(inputs)
    p = np.fromstring(tris.find(C + "p").text, sep=" ", dtype=int)
    return p[voff::n].reshape(-1, 3)


def _mesh_world_points(V, F, scale, dx, dy):
    """Branch1 mesh vertices in plantation_base frame, at this run's scale."""
    return V * scale + np.array([dx, dy, 0.0]), F


def _closest_points_all_triangles(q, V, F):
    """Closest point, distance and face normal to `q`, for EVERY triangle --
    the guts of `_closest_point_on_mesh`, exposed separately because D-47's
    overlap resolver needs more than the single nearest triangle: it searches
    outward from it until one candidate clears every already-placed fruit.

    Same algorithm as ua_ibvs_sim.anchor_attachment._tri_dist (Ericson,
    Real-Time Collision Detection sec 5.1.5), vectorised over every triangle
    at once.
    """
    A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ab, ac, ap = B - A, Cc - A, q - A
    d1 = np.einsum('ij,ij->i', ab, ap)
    d2 = np.einsum('ij,ij->i', ac, ap)
    bp = q - B
    d3 = np.einsum('ij,ij->i', ab, bp)
    d4 = np.einsum('ij,ij->i', ac, bp)
    vc = d1 * d4 - d3 * d2
    cp = q - Cc
    d5 = np.einsum('ij,ij->i', ab, cp)
    d6 = np.einsum('ij,ij->i', ac, cp)
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    n = len(F)
    closest = np.zeros((n, 3))
    assigned = np.zeros(n, dtype=bool)

    m = (d1 <= 0) & (d2 <= 0)
    closest[m & ~assigned] = A[m & ~assigned]
    assigned |= m

    m = (d3 >= 0) & (d4 <= d3)
    sel = m & ~assigned
    closest[sel] = B[sel]
    assigned |= m

    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    sel = m & ~assigned
    v = np.zeros(n)
    denom = d1 - d3
    v[sel] = d1[sel] / denom[sel]
    closest[sel] = A[sel] + v[sel, None] * ab[sel]
    assigned |= m

    m = (d6 >= 0) & (d5 <= d6)
    sel = m & ~assigned
    closest[sel] = Cc[sel]
    assigned |= m

    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    sel = m & ~assigned
    w = np.zeros(n)
    denom = d2 - d6
    w[sel] = d2[sel] / denom[sel]
    closest[sel] = A[sel] + w[sel, None] * ac[sel]
    assigned |= m

    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    sel = m & ~assigned
    w = np.zeros(n)
    denom = (d4 - d3) + (d5 - d6)
    w[sel] = (d4[sel] - d3[sel]) / denom[sel]
    closest[sel] = B[sel] + w[sel, None] * (Cc[sel] - B[sel])
    assigned |= m

    sel = ~assigned
    denom = va + vb + vc
    denom = np.where(denom == 0, 1.0, denom)
    vv, ww = vb / denom, vc / denom
    closest[sel] = A[sel] + vv[sel, None] * ab[sel] + ww[sel, None] * ac[sel]

    d = np.linalg.norm(closest - q, axis=1)
    normals = np.cross(ab, ac)
    nn = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(nn == 0, 1.0, nn)
    return d, closest, normals


def _closest_point_on_mesh(q, V, F):
    """Exact closest point on a triangle soup to `q`, and that triangle's
    face normal -- the single nearest of `_closest_points_all_triangles`."""
    d, closest, normals = _closest_points_all_triangles(q, V, F)
    i = int(np.argmin(d))
    return float(d[i]), closest[i], normals[i]


def _outward_frame(point, normal):
    """Rotation (columns local X, Y, Z) whose LOCAL -Z points along the
    OUTWARD branch normal, so a pedicel rooted here rests pointing away from
    the branch instead of into it.

    The pedicel chain hangs along its own local -Z at rest (every downstream
    joint in `generate_plantation.py._fruit_on_rachis` is offset in -Z from
    its parent: the knuckle sits at `(0, 0, -L1)`, the fruit core at
    `(0, 0, -(L2 + c*0.92))`), so local Z itself must be the INWARD direction
    for local -Z to be outward. D-47 needed this sign to be right, not just
    the position: it derives each new single fruit's WORLD centre from this
    frame to keep fruit from overlapping, which a flipped sign would get
    backwards for every anchor, truss-derived or single.

    The vendored mesh has no winding or smoothing-group guarantee
    (SOURCE.txt), so "outward" is decided against the trunk's own vertical
    axis -- away from the (x, y) centreline -- not trusted from the
    triangle's raw winding.
    """
    radial = np.array([point[0], point[1], 0.0])
    if np.linalg.norm(radial) > 1e-9 and np.dot(normal, radial) < 0:
        normal = -normal
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, normal)) > 0.98:
        tmp = np.array([1.0, 0.0, 0.0])
    z_axis = -normal
    x_axis = np.cross(tmp, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def outward_world_dir(R):
    """The pedicel's REST hang direction (local -Z) in world -- i.e. outward,
    away from the branch. See `_outward_frame`."""
    return -R[:, 2]


def _all_pj1_positions(single_plant_text):
    """{site_id: (x, y, z)} for EVERY fruit site single_plant declares, not
    just the ones this generator currently keeps -- truss selection needs to
    measure the ones it is deciding whether to drop, too."""
    out = {}
    for m in re.finditer(
            r'<joint name="(p00_t\d+_f\d+)_pj1" type="revolute">\s*'
            r'<pose relative_to="plantation_base">([^<]+)</pose>',
            single_plant_text):
        vals = [float(x) for x in m.group(2).split()]
        out[m.group(1)] = tuple(vals[:3])
    return out


def select_trusses(single_plant_text, Vw, F, max_mm=MAX_PRE_SNAP_MM):
    """Which trusses this scaled mesh can genuinely carry fruit on -- MEASURED
    against Branch1_001-mesh, not asserted. See the header and D-46.

    Returns (kept_truss_ids, rows) where rows are
    (truss_id, site_id, pre_snap_mm, kept_bool) for every site in every truss
    single_plant declares, in truss order -- the evidence for both the kept
    and the dropped trusses.
    """
    pos = _all_pj1_positions(single_plant_text)
    by_truss = {}
    for sid, xyz in pos.items():
        t = sid.split("_")[1]
        by_truss.setdefault(t, []).append((sid, xyz))
    kept, rows = [], []
    for t in sorted(by_truss, key=lambda t: int(t[1:])):
        sites = sorted(by_truss[t])
        dists = []
        for sid, xyz in sites:
            d, _p, _n = _closest_point_on_mesh(np.asarray(xyz), Vw, F)
            dists.append(d * 1000.0)
        ok = max(dists) <= max_mm
        if ok:
            kept.append(t)
        for (sid, _xyz), d_mm in zip(sites, dists):
            rows.append((t, sid, d_mm, ok))
    return kept, rows


def snap_pedicel_roots(joints, Vw, F):
    """Replace every `pj1` joint's pose with the nearest point on the
    vendored Branch1 mesh (position) and an outward-normal frame
    (orientation), instead of single_plant's copied pose. D-46.

    Returns (new_joints, rows) where rows are
    (site_id, old_xyz, new_xyz, pre_snap_mm, post_snap_mm, R) -- the evidence
    that the fix landed, in the same units the diagnosis used, PLUS the exact
    rotation written into the joint (not a value a caller re-derives).

    R MUST be carried out of here, not recomputed later from `new_xyz` by
    querying the mesh again. A point already sitting exactly on the surface
    can be equidistant (to float precision) from more than one triangle at a
    shared edge or vertex, so a second `_closest_point_on_mesh` call there can
    legitimately return a DIFFERENT winning triangle -- same position, silently
    different normal, silently different orientation. D-47 hit this: a fruit
    centre re-derived that way for an EXISTING (truss) anchor came out ~30 mm
    from the one actually baked into the SDF, in a different direction, which
    let the spacing sampler accept a new single fruit that in fact overlapped
    it. The fix is to never ask the mesh a question this function already
    answered.
    """
    pat = re.compile(
        r'(<joint name="(p00_t\d+_f\d+)_pj1" type="revolute">\s*'
        r'<pose relative_to="plantation_base">)([^<]+)(</pose>)')
    new_joints, rows = [], []
    for j in joints:
        m = pat.search(j)
        if not m:
            new_joints.append(j)
            continue
        sid = m.group(2)
        vals = [float(x) for x in m.group(3).split()]
        q = np.asarray(vals[:3])
        d0, p_new, normal = _closest_point_on_mesh(q, Vw, F)
        R = _outward_frame(p_new, normal)
        roll, pitch, yaw = _rpy_from_R(R)
        d1, _p2, _n2 = _closest_point_on_mesh(p_new, Vw, F)
        pose_txt = "%.9f %.9f %.9f %.9f %.9f %.9f" % (
            p_new[0], p_new[1], p_new[2], roll, pitch, yaw)
        rows.append((sid, tuple(vals[:3]), tuple(p_new), d0 * 1000.0, d1 * 1000.0, R))
        new_joints.append(j[:m.start(3)] + pose_txt + j[m.end(3):])
    return new_joints, rows


def _fruit_center(root_xyz, R, total_from_root_m):
    """WORLD (plantation_base-frame) centre of the fruit hanging from a `pj1`
    at `root_xyz` with orientation `R`, at rest (zero joint angle).
    `total_from_root_m` is the fixed distance from pj1 to the fruit core
    along the chain's own local -Z -- `Lp + c*0.92` in
    `generate_plantation.py`'s own notation (pedicel length plus the polar
    offset that seats the fruit against the calyx), telescoped through
    ped1/knuckle/ped2's all-zero relative poses. See D-47.

    `R` MUST be the exact rotation already written into this `pj1` (from
    `snap_pedicel_roots`'s own return, or `_outward_frame` called at SAMPLE
    time before the point is moved anywhere) -- never re-derived by querying
    the mesh again at a point already ON it. See `snap_pedicel_roots`'s
    docstring for the ~30 mm, wrong-direction bug that re-querying caused.

    Used only for FRUIT-FRUIT SPACING, never written into the SDF: the actual
    rest pose is whatever wrote `R`; this just asks where that puts the
    sphere so new fruit are not sampled on top of it.
    """
    return np.asarray(root_xyz) + outward_world_dir(R) * total_from_root_m


def resnap_avoiding_overlap(query_xyz, Vw, F, avoid, total_from_root_m,
                            fruit_radius_m, min_gap_mm=MIN_FRUIT_CLEARANCE_MM,
                            max_candidates=2000):
    """Re-derive one truss site's `pj1` pose from a DIFFERENT point of
    Branch1_001-mesh than the naive global-nearest one, because that point's
    fruit would overlap `avoid` -- D-47.

    D-46's snap picked the single closest mesh point per site, independently
    of every other site, because the only thing it checked was pj1-to-mesh
    gap. Two sites whose single_plant positions were close together can
    therefore both snap onto nearly the same patch of mesh, and their fruit
    -- which the gap check never looks at -- end up overlapping. The fix is
    not a different ALGORITHM, it is the same one searching further: try
    mesh points in order of increasing distance from `query_xyz` (so the
    result stays the smallest correction that clears the conflict, not an
    arbitrary relocation) until one produces a fruit centre that clears every
    entry in `avoid`.

    Returns (root, R, pose_txt, distance_mm) for the accepted candidate.
    Raises SystemExit if none of the nearest `max_candidates` triangles work
    -- silently keeping the overlapping one would be exactly the "passes
    when it has nothing to check" failure mode the development notes warns against.
    """
    d, closest, normals = _closest_points_all_triangles(np.asarray(query_xyz), Vw, F)
    order = np.argsort(d)
    min_gap_m = min_gap_mm * 1e-3
    for k in order[:max_candidates]:
        p = closest[k]
        R = _outward_frame(p, normals[k])
        center = _fruit_center(p, R, total_from_root_m)
        if all(np.linalg.norm(center - c) >= fruit_radius_m + r + min_gap_m
              for c, r in avoid):
            roll, pitch, yaw = _rpy_from_R(R)
            pose_txt = "%.9f %.9f %.9f %.9f %.9f %.9f" % (
                p[0], p[1], p[2], roll, pitch, yaw)
            return p, R, pose_txt, float(d[k]) * 1000.0
    raise SystemExit(
        "resnap_avoiding_overlap: no clearing point found for %s within the "
        "nearest %d triangles of Branch1_001-mesh -- the mesh may be too "
        "small or MIN_FRUIT_CLEARANCE_MM too large for this many fruit here"
        % (query_xyz, max_candidates))


def _set_pj1_pose(joints, site_id, pose_txt):
    """Overwrite ONE already-instantiated `pj1` joint's pose in-place in a
    `joints` list, by exact site id. Used to re-snap a single truss site
    after `snap_pedicel_roots` already ran once -- see
    `resnap_avoiding_overlap` and D-47.
    """
    pat = re.compile(r'(<joint name="%s_pj1"[^>]*>\s*'
                     r'<pose relative_to="plantation_base">)[^<]+(</pose>)'
                     % re.escape(site_id))
    for i, j in enumerate(joints):
        if pat.search(j):
            joints[i] = pat.sub(lambda m: m.group(1) + pose_txt + m.group(2), j)
            return
    raise SystemExit("_set_pj1_pose: %s_pj1 not found in joints" % site_id)


def _triangle_areas_and_normals(V, F):
    A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cross = np.cross(B - A, Cc - A)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / (2.0 * areas[:, None] + 1e-15)
    return areas, normals


def _fruit_mesh_z_band(Vw):
    """Eligible height band for scattering single fruit -- DERIVED from the
    mesh's own extent, not asserted. Excludes the bottom slice, which is bare
    trunk with no foliage for a pedicel to emerge from, and the top slice,
    where the scanned canopy thins to a sparse growing tip (see
    `select_trusses`'s own top-of-mesh reasoning for t05..t07). 5%/3% are
    round margins, not measured cutoffs -- there is no sharp boundary in a
    scanned mesh, only a gradient, so the choice is to stay well clear of the
    two ends rather than locate an edge that does not exist.
    """
    zmin, zmax = float(Vw[:, 2].min()), float(Vw[:, 2].max())
    span = zmax - zmin
    return zmin + 0.05 * span, zmax - 0.03 * span


def sample_single_fruit_sites(Vw, F, existing, cultivar, bio, n_target, seed,
                              min_gap_mm=MIN_FRUIT_CLEARANCE_MM, max_tries=400000):
    """~`n_target` freestanding fruit sites sampled directly on Branch1_001
    mesh -- position IS the surface point (zero snap needed, unlike the
    truss-derived sites: those existed before this body did and had to be
    projected onto it; these are native to it from the start). D-47.

    `existing` is a list of (world_xyz_centre, radius_m) for every fruit
    already on the plant (the truss-derived sites, snapped by
    `snap_pedicel_roots`) -- new sites are rejected if they would overlap one
    of these, not just each other, so this must be called after the truss
    sites are placed.

    Returns (accepted, n_tries) where each accepted entry is a dict with the
    fields needed to both write the `pj1` pose and populate an anchor: `root`
    (pj1 xyz), `pose_txt` (the SDF pose string), `center`/`radius_m` (for the
    NEXT call's `existing`), `diameter_mm`, `mass_kg`, `ripeness`, `offset_z`.
    """
    rng = np.random.RandomState(seed)
    areas, normals = _triangle_areas_and_normals(Vw, F)
    tri_z = Vw[F].mean(axis=1)[:, 2]
    z_lo, z_hi = _fruit_mesh_z_band(Vw)
    in_band = np.nonzero((tri_z >= z_lo) & (tri_z <= z_hi))[0]
    if len(in_band) == 0:
        return [], 0
    probs = areas[in_band] / areas[in_band].sum()

    d_eq_mean, d_eq_sd = cultivar["d_eq_mm"], cultivar["d_eq_sd_mm"]
    polar_ratio = cultivar["polar_ratio"]
    mass_mean_g = cultivar["mass_g"]
    Lp_m = cultivar["pedicel_length_mm"] * 1e-3
    az = bio["pedicel"]["abscission_zone_fraction"]
    stages = sorted(bio["ripeness_stages"],
                    key=lambda s: bio["ripeness_stages"][s]["index"])

    centers = [np.asarray(c) for c, _r in existing]
    radii = [r for _c, r in existing]
    min_gap_m = min_gap_mm * 1e-3
    accepted = []
    tries = 0
    while len(accepted) < n_target and tries < max_tries:
        tries += 1
        ti = in_band[rng.choice(len(in_band), p=probs)]
        tri = F[ti]
        r1, r2 = rng.random_sample(), rng.random_sample()
        sr1 = math.sqrt(r1)
        w0, w1, w2 = 1.0 - sr1, sr1 * (1.0 - r2), sr1 * r2
        root = w0 * Vw[tri[0]] + w1 * Vw[tri[1]] + w2 * Vw[tri[2]]

        # Same distribution `generate_plantation.Fruitbody.properties()` uses
        # for a truss fruit: a per-cultivar Gaussian floored at 60% of the
        # mean so a bad draw cannot produce a near-zero fruit.
        d_eq_mm = max(0.6 * d_eq_mean, rng.normal(d_eq_mean, d_eq_sd))
        radius_m = 0.5 * d_eq_mm * 1e-3
        c_polar = radius_m * polar_ratio
        lever_m = Lp_m * (1.0 - az) + c_polar * 0.92     # yaml `offset[2]`
        total_from_root_m = Lp_m + c_polar * 0.92         # pj1 -> fruit centre

        R = _outward_frame(root, normals[ti])
        center = root + outward_world_dir(R) * total_from_root_m

        ok = True
        for c_other, r_other in zip(centers, radii):
            if np.linalg.norm(center - c_other) < radius_m + r_other + min_gap_m:
                ok = False
                break
        if not ok:
            continue

        # Same basipetal ripening gradient as `_truss`'s `base_stage`/`si`:
        # riper toward the base (h -> 0), noisier per-fruit than per-truss
        # since there is no truss position to average over -- one fruit is
        # the whole sample, so it gets the same sigma `_truss` used per FRUIT
        # (0.45 stage-units), not diluted further.
        h = min(1.0, max(0.0, (root[2] - z_lo) / max(1e-9, z_hi - z_lo)))
        base_stage = (1.0 - h) * (len(stages) - 1)
        si = int(round(min(len(stages) - 1, max(0.0,
                 base_stage + rng.normal(0.0, 0.45)))))

        roll, pitch, yaw = _rpy_from_R(R)
        pose_txt = "%.9f %.9f %.9f %.9f %.9f %.9f" % (
            root[0], root[1], root[2], roll, pitch, yaw)
        mass_kg = mass_mean_g * 1e-3 * (d_eq_mm / d_eq_mean) ** 3

        accepted.append(dict(
            root=root, pose_txt=pose_txt, center=center, radius_m=radius_m,
            diameter_mm=d_eq_mm, mass_kg=mass_kg, ripeness=stages[si],
            offset_z=-lever_m))
        centers.append(center)
        radii.append(radius_m)
    return accepted, tries


def resample_truss_fruit(kept, bio, cultivar, src_cultivar, seed):
    """The truss fruit of another cultivar on the same sites: size and mass
    from its Gaussian (as sample_single_fruit_sites), ripeness drawn over ALL
    stages, seated on the SOURCE chain (whose link lengths are unchanged)."""
    rng = np.random.RandomState(seed + 7919)
    cv, src = bio["cultivars"][cultivar], bio["cultivars"][src_cultivar]
    az = bio["pedicel"]["abscission_zone_fraction"]
    Lp_m = src["pedicel_length_mm"] * 1e-3
    stages = sorted(bio["ripeness_stages"], key=lambda s: bio["ripeness_stages"][s]["index"])
    out = []
    for e in kept:
        d = max(0.6 * cv["d_eq_mm"], rng.normal(cv["d_eq_mm"], cv["d_eq_sd_mm"]))
        r = 0.5 * d * 1e-3
        lever = Lp_m * (1.0 - az) + r * cv["polar_ratio"] * 0.92
        out.append(dict(e, radius_m=round(r, 6), diameter_mm=round(d, 2),
                        mass_kg=round(cv["mass_g"] * 1e-3 * (d / cv["d_eq_mm"]) ** 3, 6),
                        ripeness=stages[rng.randint(len(stages))],
                        offset=[0.0, 0.0, round(-lever, 6)]))
    return out


def cultivar_springs(joints, bio, cultivar):
    """pj1/pj2 and abscission_x/y springs and the knuckle effort limit of
    `cultivar`, from derive_pedicel_meta.derive (the same one source)."""
    sys.path.insert(0, os.path.join(PKG, "scripts"))
    import derive_pedicel_meta as D
    m = D.derive(bio, cultivar, 0.05)        # lever-independent fields only
    out = []
    for j in joints:
        name = re.search(r'<joint name="([^"]+)"', j)
        if name and re.search(r"_pj[12]$", name.group(1)):
            j = re.sub(r"<spring_stiffness>[^<]*<", "<spring_stiffness>%.9f<"
                       % m["k_pj_Nm_per_rad"], j)
        elif name and re.search(r"_abscission_[xy]$", name.group(1)):
            j = re.sub(r"<spring_stiffness>[^<]*<", "<spring_stiffness>%.9f<"
                       % m["k_knuckle_Nm_per_rad"], j)
            j = re.sub(r"<effort>[^<]*<", "<effort>%.9f<" % m["detach_bending_moment_Nm"], j)
        out.append(j)
    return out


def pedicel_damping(joints, kept, zeta, g=9.81):
    """Every pj1/pj2/abscission_x/y damper sized for ITS OWN fruit (v6 step 1,
    user decision 2026-10-28), to damping ratio `zeta`:

        c = 2 * zeta * sqrt(k_eff * J),   J = m * (L^2 + 0.4 r^2),
        k_eff = k + m * g * L

    J is the fruit about the joint (point mass at its lever plus its own
    sphere), k_eff the joint's own spring plus the hanging fruit's gravity
    stiffness. The levers come from the chain itself: the knuckle sits L1 (the
    abscission_x pose) below pj1/pj2 and the fruit centre |offset_z| below the
    knuckle. The 0.5 g chain links are left out of J (with --fruit-shell
    copied so are the 3 sites' shells, which then get a lower ratio).

    WHY. single_plant's dampers were sized against the pedicel STALK (a few
    mg, generate_plantation.py `cd = 2*0.4*sqrt(k*m*Lp^2/3)`), the error that
    file documents and fixes for the peduncle: against the fruit the joint
    really swings they deliver zeta ~0.001-0.03, and cherry plants never came
    to rest (plantfix, 0/10 static). Returns the joints and per-joint rows."""
    by_id = {e["id"]: e for e in kept}
    l1 = {}
    for j in joints:
        mm = re.search(r'<joint name="(\S+)_abscission_x"', j)
        if mm:
            l1[mm.group(1)] = abs(float(re.search(r"<pose[^>]*>([^<]+)</pose>", j)
                                        .group(1).split()[2]))
    out, rows = [], []
    for j in joints:
        mm = re.search(r'<joint name="(\S+?)_(pj[12]|abscission_[xy])"', j)
        if not mm or mm.group(1) not in by_id:
            out.append(j)
            continue
        sid, kind = mm.groups()
        e = by_id[sid]
        m, r = float(e["mass_kg"]), float(e["radius_m"])
        lever = abs(float(e["offset"][2])) + (l1[sid] if kind.startswith("pj") else 0.0)
        k = float(re.search(r"<spring_stiffness>([^<]+)<", j).group(1))
        k_eff, J = k + m * g * lever, m * (lever * lever + 0.4 * r * r)
        c = 2.0 * zeta * math.sqrt(k_eff * J)
        old = float(re.search(r"<damping>([^<]+)<", j).group(1))
        out.append(re.sub(r"<damping>[^<]*<", "<damping>%.9g<" % c, j))
        rows.append((sid, kind, c, old / (2.0 * math.sqrt(k_eff * J))))
    return out, rows


#: A fruit site's plant-side links: the pedicel chain only. The fruit body is
#: the separate tomato_fruit model fruit_field spawns from the anchor.
CHAIN_LINKS = ("pax", "ped1", "knuckle", "ped2")
SHELL_RE = re.compile(r'name="p00_t\d+_f\d+_n\d\d(_a1|_a2|_t1|_t2|_r)?"')


def drop_fruit_shells(links, joints):
    """Remove single_plant's leftover deformable SHELLS (v6 step 1, user
    decision 2026-10-28, bug fix). Three single_plant sites carry the 18-link
    shell of a deformable-LOD fruit (6 nodes x 3 links on prismatic springs)
    whose core was replaced by the spawned tomato_fruit model. What remained
    is wrong whatever its size: it is welded to ped2, not to the fruit, so it
    stays on the plant after a detach; it holds 65 % of the SOURCE fruit's
    mass on top of the spawned body's full mass (46.6 g extra on a 71.7 g
    fruit, or on a 12 g cherry); and it has no collision mask, so it presses
    on its own fruit and its neighbours (plantfix: fruit_00 rested on
    fruit_01's n01 node). The spawned body already has the fruit's own
    radius and mass. Returns the links and joints without it."""
    keep_l = [l for l in links if not SHELL_RE.search(l.split(">", 1)[0])]
    keep_j = [j for j in joints if not SHELL_RE.search(j.split(">", 1)[0])]
    return keep_l, keep_j


def audit_fruit_bodies(links, kept, bio, cultivar, strict=True):
    """Refuse a plant whose fruit do not match their cultivar (v6 step 1).

    Per anchor (the spawned body): radius_m is half diameter_mm, mass_kg is
    the cultivar's mass scaled by (d / d_eq)^3 -- the relation both samplers
    use -- and d lies in the sampled distribution (>= 0.6 d_eq, within 6 sd).
    Per site (the plant side): nothing but the pedicel chain, so no fruit
    mass and no fruit-sized collision hangs on the plant in addition to the
    body. strict=False only reports (--fruit-shell copied, the old plant)."""
    cv = bio["cultivars"][cultivar]
    site_of = lambda n: re.match(r"(p00_[ts]\d+(?:_f\d+)?)_(\w+)$", n)  # noqa: E731
    extra = {}
    for l in links:
        mm = site_of(re.search(r'name="(\S+?)"', l).group(1))
        if mm and mm.group(2) not in CHAIN_LINKS:
            mass = sum(float(v) for v in re.findall(r"<mass>([^<]+)<", l))
            radii = [float(v) for v in re.findall(r"<radius>([^<]+)<", l)]
            m0, r0, n0 = extra.get(mm.group(1), (0.0, 0.0, 0))
            extra[mm.group(1)] = (m0 + mass, max([r0] + radii), n0 + 1)
    bad = []
    for e in kept:
        d = float(e["diameter_mm"])
        want_m = cv["mass_g"] * 1e-3 * (d / cv["d_eq_mm"]) ** 3
        if abs(float(e["radius_m"]) * 2000.0 - d) > 0.01:
            bad.append("%s: radius %.5f m vs diameter %.2f mm / 2" % (e["id"], e["radius_m"], d))
        if abs(float(e["mass_kg"]) / want_m - 1.0) > 1e-3:
            bad.append("%s: mass %.6f kg vs %s %.6f kg at d %.2f mm"
                       % (e["id"], e["mass_kg"], cultivar, want_m, d))
        if d < 0.6 * cv["d_eq_mm"] - 0.01 or abs(d - cv["d_eq_mm"]) > 6.0 * cv["d_eq_sd_mm"]:
            bad.append("%s: diameter %.2f mm outside %s %.1f +/- 6 x %.1f mm (floor 0.6 d_eq)"
                       % (e["id"], d, cultivar, cv["d_eq_mm"], cv["d_eq_sd_mm"]))
        if e["id"] in extra:
            m_x, r_x, n_x = extra[e["id"]]
            bad.append("%s: %d plant-side link(s) beyond the pedicel chain carry %.4f kg (fruit "
                       "%.4f kg) and collision radius up to %.4f m (fruit %.4f m)"
                       % (e["id"], n_x, m_x, e["mass_kg"], r_x, e["radius_m"]))
    if bad:
        msg = "FRUIT-BODY %s  %d mismatch(es) with %s:\n    %s" % (
            "FAIL" if strict else "REPORT", len(bad), cultivar, "\n    ".join(bad[:12]))
        if strict:
            raise SystemExit(msg)
        print(msg)
    else:
        print("FRUIT-BODY PASS  %d fruit: size and mass are %s's; nothing but the pedicel "
              "chain on the plant side" % (len(kept), cultivar))


def _extract_pedicel_template(links, joints, template_site):
    """Generalise one already-placed site's 4-link/4-joint pedicel chain into
    a `__SITE__`/`__POSE__` template, so a new single-fruit site can be
    instantiated without re-deriving spring stiffnesses that D-46 already
    established are identical across every site (`pedicels()`'s own
    docstring: cultivar-derived, not truss-derived).
    """
    link_re = re.compile(r'^%s_(pax|ped1|knuckle|ped2)$' % re.escape(template_site))
    joint_re = re.compile(r'^%s_(pj1|pj2|abscission_x|abscission_y)$'
                          % re.escape(template_site))
    name_of = lambda t: re.search(r'name="(\S+?)"', t).group(1)   # noqa: E731
    tmpl_links = [l for l in links if link_re.match(name_of(l))]
    tmpl_joints = [j for j in joints if joint_re.match(name_of(j))]
    if len(tmpl_links) != 4 or len(tmpl_joints) != 4:
        raise SystemExit(
            "template site %r did not yield a plain 4-link/4-joint pedicel "
            "(got %d links, %d joints) -- pick a site with no deformable-skin "
            "extras (D-47 needs a site outside t00_f03/t00_f05/t01_f06)"
            % (template_site, len(tmpl_links), len(tmpl_joints)))

    def generalize(block):
        g = block.replace(template_site, "__SITE__")
        return re.sub(r'(<pose relative_to="plantation_base">)[^<]+(</pose>)',
                      r'\1__POSE__\2', g)
    return [generalize(l) for l in tmpl_links], [generalize(j) for j in tmpl_joints]


def _instantiate_pedicel(tmpl_links, tmpl_joints, site_id, pose_txt):
    subs = lambda t: t.replace("__SITE__", site_id).replace("__POSE__", pose_txt)  # noqa: E731
    return [subs(l) for l in tmpl_links], [subs(j) for j in tmpl_joints]


def pedicels(keep_trusses):
    """Links and joints for `keep_trusses`, copied out of single_plant.

    The `pj1` JOINT POSE is fixed up afterwards by `snap_pedicel_roots` --
    everything else (spring stiffness, damping, limits, the rest of the
    ped1/knuckle/ped2 chain) is copied unchanged, because that mechanics is
    cultivar-derived and has nothing to do with which body the pedicel is
    bolted to.

    EVERY JOINT TYPE, NOT JUST revolute. A fruit site is not only the four-link
    pedicel chain: three sites (t00_f03, t00_f05, t01_f06) also carry an
    18-link deformable-contact skin -- `_nNN`, `_nNN_a1`, `_nNN_a2` spheres on
    PRISMATIC joints with their own kp/kd. An earlier cut of this generator
    matched `type="revolute"` and took those 54 links WITHOUT their 54 joints,
    which SDF accepts silently: the links become free bodies and the skin falls
    off the plant under gravity on the first step. Hence the audit below.
    """
    s = open(SINGLE).read()
    keep = re.compile(r'p00_(%s)_f\d+' % "|".join(keep_trusses))
    links, joints = [], []
    for m in re.finditer(r'<link name="(p00_t\d+_f\d+_\w+)">.*?</link>', s, re.S):
        if keep.match(m.group(1)):
            links.append(m.group(0))
    for m in re.finditer(r'<joint name="(p00_t\d+_f\d+_\w+)" type="\w+">.*?</joint>',
                         s, re.S):
        if keep.match(m.group(1)):
            joints.append(m.group(0))
    audit(links, joints)
    return links, joints


def audit(links, joints):
    """Refuse to emit a kinematically broken plant.

    Checks the two failure modes that SDF accepts without a word:
      * a link no joint parents  -> a free body that falls off the plant;
      * a joint whose parent or child link was not copied -> a dangling
        reference, which Fortress reports as a model that simply does not load.
    """
    lnames = {re.search(r'name="(\S+?)"', l).group(1) for l in links}
    children, parents = {}, set()
    for j in joints:
        jn = re.search(r'name="(\S+?)"', j).group(1)
        c = re.search(r"<child>(\S+?)</child>", j).group(1)
        p = re.search(r"<parent>(\S+?)</parent>", j).group(1)
        if c in children:
            raise SystemExit("link %s is the child of two joints (%s, %s)"
                             % (c, children[c], jn))
        children[c] = jn
        parents.add(p)
    orphan = sorted(lnames - set(children))
    if orphan:
        raise SystemExit("%d copied link(s) have no parent joint, so they would "
                         "be free bodies: %s" % (len(orphan), ", ".join(orphan[:8])))
    dangling = sorted((set(children) | parents) - lnames - {"plantation_base"})
    if dangling:
        raise SystemExit("%d joint(s) reference a link that was not copied: %s"
                         % (len(dangling), ", ".join(dangling[:8])))
    print("AUDIT     %d links, %d joints, every link parented, no dangling refs"
          % (len(links), len(joints)))


def _report_reach():
    """Derive and print the reach count instead of asserting it in prose."""
    try:
        sys.path.insert(0, PKG)
        from ua_ibvs_sim.anchor_attachment import reach_report, check
    except Exception as exc:                                  # noqa: BLE001
        print("REACH    (not derived: %s)" % exc)
        return
    sdf = os.path.join(MODEL_OUT, "model.sdf")
    for label, anc in (("aoc   ", ANCHORS_OUT), ("parent", ANCHORS_IN)):
        m = sdf if label.strip() == "aoc" else os.path.join(
            PKG, "models", "single_plant", "model.sdf")
        if not os.path.exists(m):
            continue
        n, t, rows = reach_report(m, anc, 1.00)
        near = [r for r in rows if r[3] == "marginal"]
        print("REACH    %s  %d of %d anchors inside the sequencer shell%s"
              % (label, n, t,
                 "" if not near else
                 "; MARGINAL (within 1 mm of a gate): " +
                 ", ".join("%s r_xy=%.4f dz=%+.4f" % (r[0], r[1], r[2])
                           for r in near)))
    v, d, _ = check(sdf, ANCHORS_OUT, verbose=False)
    print("ATTACH   %s  %s" % (v, d))


def assert_no_double_hyphen_in_comments(text, path):
    """`--` is ILLEGAL inside an XML comment; Gazebo accepts it anyway.

    Fortress parses with TinyXML2 (tolerant) and `ign sdf -k` reports "Valid.";
    xacro and Python's ElementTree parse with expat, which raises
    `not well-formed (invalid token)`. So a model can validate and still be
    unreadable by every Python tool in the workspace -- which is what happened
    here: two prose em-dashes and one flag name in the header meant every probe
    had to strip comments before parsing. See the development notes and D-44.
    """
    bad = []
    for m in re.finditer(r"<!--(.*?)-->", text, re.S):
        for hit in re.finditer(r"--", m.group(1)):
            line = text[:m.start() + 4 + hit.start()].count("\n") + 1
            ctx = m.group(1)[max(0, hit.start() - 50):hit.start() + 50]
            bad.append((line, " ".join(ctx.split())))
    if bad:
        raise SystemExit(
            "refusing to write %s: %d illegal '--' inside XML comment prose.\n"
            "Gazebo tolerates it; expat does not, so xacro and every Python\n"
            "tool would fail to parse the file. Use single hyphens.\n%s"
            % (path, len(bad),
               "\n".join("  line %d: ...%s..." % b for b in bad)))


def main():
    ap = argparse.ArgumentParser()
    # OPT-IN, and off by default ON PURPOSE. Publishing 94 joint states every
    # step costs RTF on a world whose floor is 0.10, and the shipped model does
    # not need them. It is required for the stiffness sweep, which has to read
    # the abscission joint angles DIRECTLY rather than infer them from fruit
    # displacement -- inferring cannot distinguish "clear of the +/-1.2 rad
    # limit" from "saturated against it", which is the whole question.
    ap.add_argument("--joint-states", action="store_true",
                    help="emit JointStatePublisher (measurement builds only)")
    # D-47: the freestanding single-fruit crop, sampled directly on
    # Branch1_001-mesh. Exposed on the command line, not just as a module
    # constant, so a density sweep does not need to edit source -- but the
    # DEFAULT reproduces the seed this file's own D-47 entry was measured at.
    ap.add_argument("--num-single-fruit", type=int, default=NUM_SINGLE_FRUIT_DEFAULT,
                    help="freestanding (non-truss) fruit to scatter on the "
                         "mesh (default %d)" % NUM_SINGLE_FRUIT_DEFAULT)
    ap.add_argument("--single-fruit-seed", type=int, default=SINGLE_FRUIT_SEED_DEFAULT,
                    help="RNG seed for single-fruit placement, for "
                         "reproducibility (default %d)" % SINGLE_FRUIT_SEED_DEFAULT)
    # v6 step H (user decision 2026-10-26): plants of OTHER cultivars for the
    # plant-model validation. Default (none): the anchor table's own cultivar
    # and the package's own output paths, byte-identical to before.
    ap.add_argument("--cultivar", default=None,
                    help="cultivar from tomato_biophysics.yaml: truss and single fruit "
                         "size/mass/ripeness and the pedicel springs/limits are its own; "
                         "the chain geometry stays the source plant's")
    # v6 step 1 (user decision 2026-10-28): pedicel dampers derived per fruit
    # to tomato_biophysics.yaml pedicel.damping_ratio (`pedicel_damping`);
    # copied restores single_plant's values unchanged (byte-identical model).
    ap.add_argument("--pedicel-damping", choices=("ratio", "copied"), default="ratio",
                    help="pj/knuckle dampers: ratio (derived per fruit, default) or copied")
    # v6 step 1 (user decision 2026-10-28, bug fix): drop single_plant's
    # leftover fruit shells (`drop_fruit_shells`); copied keeps them.
    ap.add_argument("--fruit-shell", choices=("drop", "copied"), default="drop",
                    help="single_plant's deformable fruit shells: drop (default) or copied")
    ap.add_argument("--out-model", default=None, help="write model.sdf/config here")
    ap.add_argument("--out-anchors", default=None, help="write the anchor table here")
    args = ap.parse_args()
    global MODEL_OUT, ANCHORS_OUT
    MODEL_OUT = args.out_model or MODEL
    if args.out_anchors:
        ANCHORS_OUT = args.out_anchors
    os.makedirs(MODEL_OUT, exist_ok=True)
    if os.path.abspath(MODEL_OUT) != os.path.abspath(MODEL) and not os.path.exists(
            os.path.join(MODEL_OUT, "meshes")):
        # the attachment check resolves the branch mesh beside the SDF
        os.symlink(os.path.join(MODEL, "meshes"), os.path.join(MODEL_OUT, "meshes"))
    root, geoms = load_geometries()
    allpts = np.vstack([p for _, p in geoms.values()])
    native_h = allpts[:, 2].max() - allpts[:, 2].min()
    scale = TARGET_HEIGHT_M / native_h

    # Trunk axis: the asset is not centred on its own stem. Take the centroid
    # of the lowest 150 mm of geometry as the stem foot and shift the mesh so
    # the stem, not the bounding box, stands on the model origin.
    low = allpts[allpts[:, 2] < 0.15]
    tx, ty = low[:, 0].mean(), low[:, 1].mean()
    dx, dy = -tx * scale, -ty * scale

    print("MESH   native h=%.4f m  bbox=%s" % (native_h, np.round(allpts.max(0) - allpts.min(0), 4)))
    print("SCALE  %.5f  -> height %.3f m, canopy %.3f m across"
          % (scale, native_h * scale, (allpts[:, 0].max() - allpts[:, 0].min()) * scale))
    print("TRUNK  native foot (%.4f, %.4f) -> visual offset (%+.4f, %+.4f)" % (tx, ty, dx, dy))

    parts = split_dae(root, geoms)
    print("PARTS")
    for n, p, sz, nv in parts:
        print("   %-9s %7d B  %5d verts  %s" % (n, sz, nv, os.path.relpath(p, PKG)))

    # WHICH TRUSSES THE MESH CAN ACTUALLY CARRY -- measured, not listed. See
    # the header's "WHICH TRUSSES" section and D-46.
    branch_el, branch_V = geoms["Branch1_001-mesh"]
    branch_F = _triangle_indices(branch_el)
    Vw, Fw = _mesh_world_points(branch_V, branch_F, scale, dx, dy)
    single_text = open(SINGLE).read()
    keep_trusses, truss_rows = select_trusses(single_text, Vw, Fw)
    print("TRUSSES  every single_plant site vs. Branch1_001-mesh, "
          "before any fix, tol=%.0f mm:" % MAX_PRE_SNAP_MM)
    print("  %-6s %-14s %10s  %s" % ("truss", "site", "pre_mm", "verdict"))
    for t, sid, d_mm, ok in truss_rows:
        print("  %-6s %-14s %10.2f  %s"
              % (t, sid, d_mm, "keep" if ok else "DROP -- too far from mesh"))
    print("TRUSSES  kept: %s (dropped: %s)"
          % (", ".join(keep_trusses) or "-",
             ", ".join(sorted(set(r[0] for r in truss_rows) - set(keep_trusses))) or "-"))

    links, joints = pedicels(keep_trusses)
    if args.fruit_shell == "drop":
        n_l, n_j = len(links), len(joints)
        links, joints = drop_fruit_shells(links, joints)
        print("SHELLS   dropped %d links, %d joints of single_plant's leftover fruit shells"
              % (n_l - len(links), n_j - len(joints)))
    sites = sorted({re.match(r'(p00_t\d+_f\d+)', re.search(r'name="(\S+?)"', l).group(1)).group(1)
                    for l in links})
    print("PEDICELS  %d links, %d joints, %d fruit sites (trusses %s)"
          % (len(links), len(joints), len(sites), ",".join(keep_trusses)))

    # THE FIX: every pj1 root moves onto the mesh it actually hangs from,
    # instead of single_plant's copied pose. Printed as evidence, both
    # directions -- what was wrong (pre_mm, already shown above per truss) and
    # what the fix produced (post_mm, which must be ~0 by construction: it is
    # the same nearest-point query evaluated at the point it just returned).
    joints, snap_rows = snap_pedicel_roots(joints, Vw, Fw)
    print("ATTACH-FIX  pj1 root moved onto Branch1_001-mesh (D-46):")
    print("  %-14s %-24s %-24s %10s %10s"
          % ("site", "old_xyz_m", "new_xyz_m", "pre_mm", "post_mm"))
    for sid, old, new, pre_mm, post_mm, _R in snap_rows:
        print("  %-14s (%+.4f,%+.4f,%+.4f)  (%+.4f,%+.4f,%+.4f)  %10.2f %10.4f"
              % (sid, old[0], old[1], old[2], new[0], new[1], new[2], pre_mm, post_mm))

    # THE TRUSS-DERIVED CROP, BEFORE ADDING SINGLE FRUIT (D-47's "before").
    # Its own attachment PASS was already re-affirmed above (ATTACH-FIX,
    # post_mm ~0 for every row); this is just the count that fact applies to.
    parent_anchors = yaml.safe_load(open(ANCHORS_IN))["fruit_anchors"]
    kept = [e for e in parent_anchors
           if any(e["id"].startswith("p00_" + t) for t in keep_trusses)]
    print("BEFORE-SINGLE  %d truss-derived fruit (trusses %s), all attached (D-46)"
          % (len(kept), ", ".join(keep_trusses)))

    # ~100 FREESTANDING SINGLE FRUIT, SAMPLED DIRECTLY ON Branch1_001-mesh.
    # D-47. Not copied from single_plant (it has none to copy -- every one of
    # its fruit sites is truss-clustered, D-38) and not snapped after the
    # fact (unlike the truss sites, these are native to this mesh from the
    # moment they are sampled, so their position IS the surface point).
    src_meta = (yaml.safe_load(open(ANCHORS_IN)) or {}).get("meta") or {}
    cultivar_name = src_meta.get("cultivar")
    bio = yaml.safe_load(open(BIO))
    other_cultivar = args.cultivar is not None and args.cultivar != cultivar_name
    src_cultivar = cultivar_name
    if other_cultivar:
        if args.cultivar not in bio["cultivars"]:
            raise SystemExit("--cultivar %r is not in %s" % (args.cultivar, sorted(bio["cultivars"])))
        cultivar_name = args.cultivar
        kept = resample_truss_fruit(kept, bio, cultivar_name, src_cultivar,
                                    int(args.single_fruit_seed))
        print("CULTIVAR  %s (chain geometry of %s): %d truss fruit resampled, ripeness %s"
              % (cultivar_name, src_cultivar, len(kept),
                 sorted({e["ripeness"] for e in kept})))
    single_rows = []
    if not cultivar_name or cultivar_name not in bio["cultivars"]:
        print("SINGLE-FRUIT  SKIPPED: %s has no meta.cultivar in %s, so there is "
              "no biology to sample fruit size/mass from. Run "
              "scripts/derive_pedicel_meta.py on it first."
              % (os.path.relpath(ANCHORS_IN, PKG), sorted(bio["cultivars"])))
    else:
        cultivar = bio["cultivars"][cultivar_name]
        if other_cultivar:
            # the pedicel chain (link lengths) is the source plant's
            cultivar = dict(cultivar, pedicel_length_mm=bio["cultivars"][src_cultivar][
                "pedicel_length_mm"])
        az = bio["pedicel"]["abscission_zone_fraction"]
        Lp_m = cultivar["pedicel_length_mm"] * 1e-3
        # Existing (truss-derived) fruit centres, so new sites are rejected
        # for overlapping THEM too, not just each other. Also cross-checked
        # against EACH OTHER here (D-47): D-46 only ever checked pj1-to-mesh
        # gap, never fruit-to-fruit spacing, so two truss anchors snapped onto
        # nearby points of the same mesh could overlap and nothing would have
        # caught it. `by_sid` carries the EXACT `R` each pose was written
        # with -- see `_fruit_center`'s docstring for why re-deriving it here
        # would be wrong.
        by_sid = {sid: (new, R) for sid, _old, new, _pre, _post, R in snap_rows}
        pre_by_sid = {sid: pre for sid, _old, _new, pre, _post, _R in snap_rows}
        old_by_sid = {sid: old for sid, old, _new, _pre, _post, _R in snap_rows}
        kept_by_id = {e["id"]: e for e in kept}
        total_from_root_of = lambda e: Lp_m * az + abs(e["offset"][2])  # noqa: E731

        def _truss_centers():
            out = []
            for e in kept:
                root, R = by_sid[e["id"]]
                out.append((e["id"], _fruit_center(root, R, total_from_root_of(e)),
                           float(e["radius_m"])))
            return out

        # RESOLVE, DO NOT JUST REPORT. D-46 checked pj1-to-mesh gap only; two
        # truss anchors whose single_plant positions were close together can
        # independently snap onto nearly the same patch of mesh and end up
        # with overlapping FRUIT, which nothing before this checked. Fixed by
        # re-snapping the worse-fitting of any overlapping pair (larger
        # original single_plant<->mesh distance) onto the next mesh point
        # that clears every other fruit -- the `pj1` POSE is the one
        # truss-derived field D-46 already established is derived, not
        # copied, so moving it further is consistent with that, not a
        # violation of it. See `resnap_avoiding_overlap` and D-47.
        resolved = []
        for _attempt in range(len(kept)):
            centers = _truss_centers()
            bad = None
            for i in range(len(centers)):
                ai, ca, ra = centers[i]
                for aj, cb, rb in centers[i + 1:]:
                    gap = np.linalg.norm(ca - cb) - (ra + rb)
                    if gap < 0.0:
                        bad = (ai, aj, gap)
                        break
                if bad:
                    break
            if not bad:
                break
            a, b, gap = bad
            victim = a if pre_by_sid[a] >= pre_by_sid[b] else b
            e = kept_by_id[victim]
            avoid = [(c, r) for sid, c, r in centers if sid != victim]
            new_root, new_R, pose_txt, dist_mm = resnap_avoiding_overlap(
                old_by_sid[victim], Vw, Fw, avoid, total_from_root_of(e),
                float(e["radius_m"]))
            _set_pj1_pose(joints, victim, pose_txt)
            by_sid[victim] = (new_root, new_R)
            resolved.append((victim, b if victim == a else a,
                            -gap * 1000.0, dist_mm))
        else:
            raise SystemExit(
                "could not resolve all truss-derived fruit overlaps within "
                "%d attempts -- MIN_FRUIT_CLEARANCE_MM may be too large for "
                "this mesh, or resnap_avoiding_overlap's search radius too "
                "small" % len(kept))
        if resolved:
            print("SINGLE-FRUIT  RESOLVED %d truss-derived overlap(s) -- D-46 "
                  "never checked fruit-to-fruit spacing, only pj1-to-mesh gap "
                  "(D-47):"
                  % len(resolved))
            for victim, other, overlap_mm, dist_mm in resolved:
                print("    %-14s re-snapped (was overlapping %-14s by "
                      "%.2f mm) -> new mesh point %.2f mm from its "
                      "single_plant position" % (victim, other, overlap_mm, dist_mm))
        existing = [(c, r) for _sid, c, r in _truss_centers()]

        n_single = int(getattr(args, "num_single_fruit", NUM_SINGLE_FRUIT_DEFAULT))
        seed = int(getattr(args, "single_fruit_seed", SINGLE_FRUIT_SEED_DEFAULT))
        accepted, n_tries = sample_single_fruit_sites(
            Vw, Fw, existing, cultivar, bio, n_single, seed)
        print("SINGLE-FRUIT  requested %d, placed %d (seed=%d, %d samples tried, "
              "tol=%.1f mm clearance)"
              % (n_single, len(accepted), seed, n_tries, MIN_FRUIT_CLEARANCE_MM))
        if len(accepted) < n_single:
            print("SINGLE-FRUIT  WARNING: could not fit the remaining %d within "
                  "%d tries at %.1f mm clearance -- the eligible band is "
                  "saturated at this density, not a bug. Widen the mesh, lower "
                  "the target, or accept the shortfall."
                  % (n_single - len(accepted), n_tries, MIN_FRUIT_CLEARANCE_MM))

        template_site = sites[0]
        tmpl_links, tmpl_joints = _extract_pedicel_template(links, joints, template_site)
        for i, site in enumerate(accepted):
            sid = "p00_s%03d" % i
            new_links, new_joints = _instantiate_pedicel(
                tmpl_links, tmpl_joints, sid, site["pose_txt"])
            links.extend(new_links)
            joints.extend(new_joints)
            kept.append(dict(
                name="fruit_%02d" % (len(kept)),
                id=sid, link="%s_ped2" % sid,
                offset=[0.0, 0.0, round(site["offset_z"], 6)],
                radius_m=round(site["radius_m"], 6),
                diameter_mm=round(site["diameter_mm"], 2),
                mass_kg=round(site["mass_kg"], 6),
                ripeness=site["ripeness"],
                mu=float(bio["contact"]["mu_rubber"])))
            single_rows.append((sid, site["root"], site["diameter_mm"],
                                site["ripeness"]))
        sites = sorted(sites + ["p00_s%03d" % i for i in range(len(accepted))])
        print("SINGLE-FRUIT  size/ripeness spread: d_eq %.1f .. %.1f mm, "
              "ripeness %s"
              % (min((r[2] for r in single_rows), default=float("nan")),
                 max((r[2] for r in single_rows), default=float("nan")),
                 ", ".join("%s=%d" % (s, sum(1 for r in single_rows if r[3] == s))
                           for s in sorted(bio["ripeness_stages"],
                                          key=lambda s: bio["ripeness_stages"][s]["index"])
                           if any(r[3] == s for r in single_rows))))

    vis = []
    for (node, _gid, tex, amb, dif), (_n, _p, _sz, _nv) in zip(PARTS, parts):
        vis.append("""      <visual name="body_%s">
        <pose>%.5f %.5f 0 0 0 0</pose>
        <geometry>
          <mesh>
            <uri>model://tomato_plant_aoc/meshes/parts/%s.dae</uri>
            <scale>%.6f %.6f %.6f</scale>
          </mesh>
        </geometry>
        <material>
          <ambient>%s 1</ambient>
          <diffuse>%s 1</diffuse>
          <specular>0.05 0.05 0.05 1</specular>
          <double_sided>true</double_sided>
          <pbr>
            <metal>
              <albedo_map>model://tomato_plant_aoc/materials/textures/%s</albedo_map>
              <metalness>0.0</metalness>
              <roughness>0.9</roughness>
            </metal>
          </pbr>
        </material>
        <cast_shadows>true</cast_shadows>
      </visual>""" % (node, dx, dy, node, scale, scale, scale, amb, dif, tex))

    # THE ABSCISSION ANGLES ARE NOT OPTIONAL ANY MORE. abscission_node decides
    # detachment from the moment at the knuckle, M = k_knuckle * |theta|, and
    # theta is a joint angle it cannot infer from displacement (D-43 step (b)).
    # Without this the node correctly refuses to detach anything and no pick on
    # this scene can ever complete.
    #
    # RESTRICTED, which is what makes it affordable. The unrestricted publisher
    # below -- still available behind the joint-states flag for a stiffness
    # sweep -- emits all 94 joints every step, which this world cannot spare.
    # These 2 per fruit are the only ones any consumer reads.
    abs_joints = "\n".join(
        "      <joint_name>%s_abscission_%s</joint_name>" % (sid, ax)
        for sid in sites for ax in ("x", "y"))
    jsp = ("""
    <!-- The %d abscission joint angles, and nothing else: 2 per fruit site.
         abscission_node reads these to compute the knuckle moment; see D-43
         step (b) and config/gz_bridge.yaml.
    -->
    <plugin filename="ignition-gazebo-joint-state-publisher-system"
            name="ignition::gazebo::systems::JointStatePublisher">
%s
    </plugin>
""" % (2 * len(sites), abs_joints))
    if args.joint_states:
        jsp += """
    <!-- MEASUREMENT BUILD ONLY (make_aoc_plant.py, joint-states flag). Every
         joint angle, for a stiffness sweep. 94 joints every step is RTF this
         world cannot spare, so do not ship it.
    -->
    <plugin filename="ignition-gazebo-joint-state-publisher-system"
            name="ignition::gazebo::systems::JointStatePublisherAll"/>
"""
    if other_cultivar:
        joints = cultivar_springs(joints, bio, cultivar_name)
    if cultivar_name in bio["cultivars"]:
        audit_fruit_bodies(links, kept, bio, cultivar_name, strict=args.fruit_shell == "drop")
    if args.pedicel_damping == "ratio":
        zeta = float(bio["pedicel"]["damping_ratio"])
        joints, damp_rows = pedicel_damping(joints, kept, zeta)
        was = sorted(r[3] for r in damp_rows)
        print("DAMPING  %d pedicel joints sized to zeta %.3f for their own fruit (was "
              "%.4f .. %.4f, median %.4f, with single_plant's dampers)"
              % (len(damp_rows), zeta, was[0], was[-1], was[len(was) // 2]))
        pedicel_mech = ("has its stiffness COPIED from single_plant and its\n"
                        "    damping DERIVED per fruit to zeta %.3f," % zeta)
        damping_hdr = ("\n  The pj/knuckle DAMPING is not copied: each damper is derived for\n"
                       "  its own fruit to zeta %.3f (tomato_biophysics.yaml\n"
                       "  pedicel.damping_ratio, make_aoc_plant.py pedicel_damping)." % zeta)
    else:
        pedicel_mech = ("has its stiffness and damping COPIED\n"
                        "    from single_plant unchanged, not re-derived and")
        damping_hdr = ""
    sdf = HEADER % dict(jsp=jsp, scale=scale, height=native_h * scale, native=native_h,
                        dx=dx, dy=dy,
                        rx=ROOT_POSE[0], ry=ROOT_POSE[1], rz=ROOT_POSE[2],
                        stem_h=native_h * scale * 0.98,
                        stem_z=native_h * scale * 0.49,
                        visuals="\n".join(vis),
                        links="\n    ".join(links),
                        joints="\n    ".join(joints),
                        nsites=len(sites), ntrusses=len(keep_trusses),
                        damping_hdr=damping_hdr)
    assert_no_double_hyphen_in_comments(sdf, os.path.join(MODEL_OUT, "model.sdf"))
    with open(os.path.join(MODEL_OUT, "model.sdf"), "w") as fh:
        fh.write(sdf)

    with open(os.path.join(MODEL_OUT, "model.config"), "w") as fh:
        fh.write(CONFIG % dict(nsites=len(sites), height=native_h * scale,
                               pedicel_mech=pedicel_mech))

    with open(ANCHORS_OUT, "w") as fh:
        fh.write(ANCHOR_HDR % dict(n_truss=len(kept) - len(single_rows),
                                   total=len(parent_anchors),
                                   trusses=", ".join(keep_trusses),
                                   n_single=len(single_rows), n=len(kept)))
        fh.write("fruit_anchors:\n")
        for e in kept:
            fh.write("  - name: %s\n    id: %s\n    link: %s\n"
                     "    offset: [%.6f, %.6f, %.6f]\n    radius_m: %.6f\n"
                     "    diameter_mm: %.2f\n    mass_kg: %.6f\n"
                     "    ripeness: %s\n    mu: %.3f\n"
                     % (e["name"], e["id"], e["link"], e["offset"][0], e["offset"][1],
                        e["offset"][2], e["radius_m"], e["diameter_mm"], e["mass_kg"],
                        e["ripeness"], e["mu"]))
    print("ANCHORS  %d total (%d truss-derived + %d single) -> %s"
          % (len(kept), len(kept) - len(single_rows), len(single_rows),
             os.path.relpath(ANCHORS_OUT, PKG)))
    _report_reach()
    # RE-DERIVE THE META for the subset. The parent table's meta describes the
    # parent's levers; this table has its own anchors, so the per-anchor
    # k_series and detach_force must be recomputed rather than copied. One
    # source (tomato_biophysics.yaml), recomputed per table. See D-43.
    cultivar = cultivar_name
    if cultivar:
        os.system("python3 %s --anchors %s --cultivar %s"
                  % (os.path.join(PKG, "scripts", "derive_pedicel_meta.py"),
                     ANCHORS_OUT, cultivar))
    else:
        print("WARNING: %s has no meta.cultivar, so the subset table carries no "
              "derived mechanics. Run scripts/derive_pedicel_meta.py by hand."
              % os.path.relpath(ANCHORS_IN, PKG))


CONFIG = """<?xml version="1.0"?>
<model>
  <name>tomato_plant_aoc</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>ua_ibvs_sim</name><email>lasithdamindu2001new@gmail.com</email></author>
  <description>
    Greenhouse tomato whose BODY is real scanned/modelled geometry, vendored
    from aoc_tomato_farm (see SOURCE.txt), scaled to %(height).3f m.

    THE ASSET CARRIES NO FRUIT. Its six parts are Branch, Leaf x2 and
    Blossom x3 -- there is no tomato in it. Harvestable fruit are therefore
    still separate `tomato_fruit` models, spawned by fruit_field onto the
    %(nsites)d anchor links below and held by DetachableJoint, exactly as on
    model://single_plant. The compliant pedicel (pj1/pj2 truss spring,
    abscission_x/abscission_y breakaway) %(pedicel_mech)s not replaced by a fixed
    joint -- but its pj1 ROOT POSE is derived against this model's own
    Branch1.dae, not copied (D-46), so the pedicel actually starts on the
    plant it is attached to.

    Generated by scripts/make_aoc_plant.py -- do not edit model.sdf by hand.
  </description>
</model>
"""

ANCHOR_HDR = """# GENERATED by scripts/make_aoc_plant.py -- do not edit by hand.
# %(n)d fruit total: %(n_truss)d truss-derived (a subset of
# config/fruit_anchors.yaml: %(n_truss)d of %(total)d sites, trusses
# %(trusses)s) + %(n_single)d FREESTANDING single fruit (D-47), sampled
# directly on this model's own Branch1.dae -- not a subset of anything, they
# do not exist in fruit_anchors.yaml at all.
#
# TRUSS-DERIVED FIELDS ARE COPIED UNCHANGED from fruit_anchors.yaml -- same
# ids, same anchor links, same offsets, radii, masses, ripeness and mu --
# because models/tomato_plant_aoc reuses single_plant's pedicel SPRING
# MECHANICS verbatim. Only the plant BODY differs, and the pj1 ROOT POSE each
# pedicel actually hangs from: that is re-derived per run against this
# model's own Branch1.dae, not copied (D-46).
#
# SINGLE-FRUIT FIELDS ARE DERIVED, NOT COPIED, because there is no
# fruit_anchors.yaml entry to copy: position is a direct sample of
# Branch1.dae's surface, size/ripeness are drawn from the same cultivar
# distribution and basipetal-ripening gradient generate_plantation.py uses
# per truss, applied here per fruit against height instead of truss index.
# See `sample_single_fruit_sites` and D-47.
#
# WHICH TRUSSES ARE KEPT IS MEASURED, NOT LISTED -- see make_aoc_plant.py's
# `select_trusses` and its header. A truss survives only if every one of its
# single_plant fruit sites sits within MAX_PRE_SNAP_MM of the scaled mesh; the
# set this produced on the run that generated this file is %(trusses)s, and it
# is printed (`TRUSSES kept ...`) every time the generator runs, never
# asserted here where it can go stale. The single-fruit COUNT is not written
# down here either -- it depends on --num-single-fruit and how many fit at
# MIN_FRUIT_CLEARANCE_MM, and is printed (`SINGLE-FRUIT ...`) every run.
"""

HEADER = '''<?xml version="1.0" ?>
<!--
  GENERATED by scripts/make_aoc_plant.py. DO NOT EDIT BY HAND.

  Greenhouse tomato with a REAL MESH BODY and single_plant's compliant pedicels.

  MESH.      meshes/parts/*.dae, split out of meshes/tomato_plant.dae (vendored
             from aoc_tomato_farm, see SOURCE.txt). COLLADA, Z_UP, metres,
             native height %(native).4f m, 27126 triangles over six parts.
             Split per part because each part needs its own texture and the
             asset binds none: it has no library_materials at all.

  SCALE      %(scale).5f uniform -> %(height).3f m.
             source: docs/crop_model_refs.md section 2, "A fruiting greenhouse
             tomato is 1.5-2.0 m"; 2.000 is that band's upper end, chosen (not
             the 1.750 midpoint used before D-46) because it is what brings
             truss t04 within MAX_PRE_SNAP_MM of this mesh, see
             make_aoc_plant.py's TARGET_HEIGHT_M comment.

  VISUAL     offset (%(dx)+.4f, %(dy)+.4f) puts the STEM on the model origin.
  OFFSET     The asset is not centred on its own stem; its bounding box is,
             and the two differ by ~60 mm, which is half a fruit diameter.

  COLLISION IS PRIMITIVE, AND THERE IS DELIBERATELY NO CANOPY COLLIDER.
  =====================================================================
  The visual is 27k triangles; DART broad-phases every collider on every one of
  500 steps a second, so the mesh is NOT reused for collision (the development notes'
  hardware budget, and the task brief's own rule). One stem cylinder is all
  that is kept.

  A canopy collider was considered and REJECTED. model://single_plant has none
  either: it carries 60 thin truss/stem cylinders and no foliage volume. A
  0.5 m canopy cylinder here would enclose every anchor site, so the gripper
  would collide with the foliage volume before it could ever reach a fruit:
  it would not make grasping harder, it would make it impossible. Leaf-level
  contact needs per-leaf convex hulls, which is a separate measured change.

  THE PEDICEL SPRING IS single_plant's, VERBATIM. THE ROOT POSE IS NOT (D-46).
  =============================================================================
  %(nsites)d fruit sites total, over %(ntrusses)d trusses PLUS whatever
  freestanding single-fruit sites the num_single_fruit option asked for (D-47, see
  the `SINGLE-FRUIT` log line for the count this run actually placed). Trusses
  are kept because MEASURING them against this model's own Branch1_001-mesh
  put every one of their sites within MAX_PRE_SNAP_MM (see
  make_aoc_plant.py's `select_trusses`), not because a truss letter said so;
  single fruit are sampled directly on that same mesh, so there is no
  correspondence to measure: their position IS the surface. Every site,
  truss or single, is the same four-link, four-joint chain: pax -> ped1 ->
  knuckle -> ped2, driven by pj1/pj2 (truss spring, k = 0.011216 N m/rad) and
  abscission_x/abscission_y (breakaway, k = 0.078511 N m/rad, effort
  0.052740 N m), all with <implicit_spring_damper>, copied out of
  models/single_plant/model.sdf by the generator, not retyped; the single
  sites reuse the identical template (`_extract_pedicel_template`), because
  D-46 already established this mechanics is cultivar-derived, not
  truss-derived. The pj1 JOINT POSE is the one field NOT copied: for a truss
  site it is replaced with the nearest point on this model's own
  Branch1_001-mesh (position) and an outward-normal frame (orientation),
  because single_plant's pose describes a rachis this body does not have; for
  a single-fruit site it was never anything else. See
  `snap_pedicel_roots` and D-46. the development notes records that DART honours
  <spring_stiffness> where Classic ignored it, so these are real springs.%(damping_hdr)s

  Link names are single_plant's, so config/fruit_anchors_aoc.yaml is a strict
  subset of config/fruit_anchors.yaml and nothing downstream learns a new name.

  ROOT POSE IS BAKED, NOT SET BY <include><pose>.
  ===============================================
  (%(rx).3f, %(ry).3f, %(rz).3f), inherited from single_plant and deliberately
  identical: the anchor offsets, the crate pose and the camera framing were all
  placed against it. See config/single_plant.yaml scene.plant_root_pose.
-->
<sdf version="1.9">
  <model name="tomato_plant_aoc">
%(jsp)s    <joint name="world_joint" type="fixed">
      <pose relative_to="__model__">%(rx)s %(ry)s %(rz)s 0 -0 0</pose>
      <parent>world</parent>
      <child>plantation_base</child>
    </joint>

    <link name="plantation_base">
      <pose relative_to="world_joint">0 0 0 0 0 0</pose>
      <inertial>
        <pose>0 0 0.6 0 0 0</pose>
        <mass>9.6</mass>
        <inertia>
          <ixx>1.42</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>1.42</iyy><iyz>0</iyz><izz>0.31</izz>
        </inertia>
      </inertial>

%(visuals)s

      <!-- the trained stem, and nothing else. See the header. -->
      <collision name="stem_collision">
        <pose>0 0 %(stem_z).4f 0 0 0</pose>
        <geometry>
          <cylinder><radius>0.016</radius><length>%(stem_h).4f</length></cylinder>
        </geometry>
        <surface>
          <friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction>
          <contact><ode><kp>500000</kp><kd>50</kd></ode></contact>
        </surface>
      </collision>
    </link>

    %(links)s

    %(joints)s
  </model>
</sdf>
'''


if __name__ == "__main__":
    sys.exit(main())
