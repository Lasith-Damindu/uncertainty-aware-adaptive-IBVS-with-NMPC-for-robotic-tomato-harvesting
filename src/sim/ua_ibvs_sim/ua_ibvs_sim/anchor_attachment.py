#!/usr/bin/env python3
"""Is every fruit anchor actually ON a branch?

    ros2 run ua_ibvs_sim check_anchor_attachment
    ros2 run ua_ibvs_sim check_anchor_attachment --scene bio --tol-mm 5

WHY THIS EXISTS
---------------
`config/fruit_anchors*.yaml` says which scaffold LINK a fruit hangs from and
where in that link's frame its centre is. It does not, and cannot, say whether
the pedicel's root is anywhere near a piece of plant. Nothing in this workspace
checked that, and the consequence was measured on 2026-09-09:

  models/tomato_plant_aoc -- the plant `scene:=bio` loaded BY DEFAULT -- carries
  single_plant's pj1/pj2 joint poses COPIED VERBATIM onto an unrelated
  27126-triangle vendored mesh. Those poses were computed from single_plant's
  generated rachis cylinders, which the aoc body does not have. MEASURED: the
  ten pedicel roots sat 15.5 .. 109.7 mm from the nearest woody or truss
  surface, median 82.0 mm, i.e. up to 4.0 fruit radii out in clear air. Every
  servo, detachment and success-rate result taken on that scene was taken
  against geometry with no physical basis. See D-44.

WHAT IT MEASURES, AND AT WHAT RESOLUTION
----------------------------------------
For each anchor it resolves the joint `<id>_pj1` -- the pedicel root, the point
where the pedicel meets the plant -- through the model's own SDF pose graph at
zero joint angle, then takes the SIGNED distance to the nearest woody or truss
surface:

  * primitive cylinders (stem internodes, peduncles, rachis segments, a bare
    stem collider) -- exact point-to-finite-cylinder, signed by the radius, so a
    root on the centreline reads as -r and a root in the air reads positive.
  * triangle meshes (a vendored branch or flower-truss part) -- exact
    point-to-triangle over the whole soup. Resolution is bounded by the mesh's
    own tessellation; the routine is validated against nearest-VERTEX distance,
    which it must never exceed.

LEAVES ARE NOT WOODY. A pedicel emerging from the middle of a leaf blade is not
attached to anything, so leaf geometry is excluded from the surface set and
reported separately.

IT FAILS INCONCLUSIVE, NEVER VACUOUSLY
--------------------------------------
If a model offers no woody or truss surface to measure against, this returns
INCONCLUSIVE, not PASS. A guard that passes when it has nothing to check is how
the aoc plant went unexamined for as long as it did.
"""
import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

try:
    import yaml
except ImportError:                                       # pragma: no cover
    yaml = None

#: Default tolerance. The pedicel root belongs INSIDE the branch it grows from;
#: on a correctly generated scaffold it sits on the rachis centreline, i.e. one
#: rachis radius inside the surface. 5 mm of slack outward covers mesh
#: tessellation and any legitimate standoff without admitting a fruit hanging in
#: air -- the failure this exists to catch was 15.5 mm at its very best.
DEFAULT_TOL_MM = 5.0

#: Lumped-primitive names that ARE plant structure a fruit may hang from.
WOODY_PRIM = re.compile(r"^p\d+_(?:i\d+|t\d+_ped|t\d+_r\d+)|^stem")
#: Mesh visual names that ARE woody or a flower truss. Leaves are excluded on
#: purpose -- see the module docstring.
WOODY_MESH = re.compile(r"(?:branch|stem|truss|blossom|rachis|peduncle)", re.I)
LEAF_MESH = re.compile(r"leaf|leaflet|foliage", re.I)


# --------------------------------------------------------------------- maths
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _rpy_from_R(R):
    """Inverse of `_rpy`: (roll, pitch, yaw) for R = Rz(yaw) Ry(pitch) Rx(roll).

    Shared here (not duplicated per caller) because D-47 already hit the
    class of bug this invites: `make_aoc_plant.py` needed exactly this
    inverse and, before this function existed here, kept its own copy.
    `fruit_field.py`'s calyx placement (D-51) needs it too. One function.
    """
    pitch = math.asin(max(-1.0, min(1.0, -R[2][0])))
    roll = math.atan2(R[2][1], R[2][2])
    yaw = math.atan2(R[1][0], R[0][0])
    return roll, pitch, yaw


def _mv(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def _mm(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


def _add(a, b):
    return [a[i] + b[i] for i in range(3)]


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _nrm(a):
    return math.sqrt(_dot(a, a))


def _pose(el):
    if el is None or el.text is None:
        return ([0.0, 0.0, 0.0], _rpy(0, 0, 0))
    v = [float(x) for x in el.text.split()]
    while len(v) < 6:
        v.append(0.0)
    return (v[:3], _rpy(v[3], v[4], v[5]))


def _seg_dist(q, p0, p1):
    """Distance from q to the segment p0-p1, and the foot of the perpendicular."""
    d = _sub(p1, p0)
    L2 = _dot(d, d)
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, _dot(_sub(q, p0), d) / L2))
    return _nrm(_sub(q, _add(p0, [t * d[i] for i in range(3)]))), t


def _tri_dist(q, a, b, c):
    """Exact point-to-triangle distance (Ericson, Real-Time Collision Detection)."""
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(q, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return _nrm(ap)
    bp = _sub(q, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return _nrm(bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 <= d1 and d3 <= 0:
        v = d1 / (d1 - d3)
        return _nrm(_sub(q, _add(a, [v * ab[i] for i in range(3)])))
    cp = _sub(q, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return _nrm(cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 <= d2 and d6 <= 0:
        w = d2 / (d2 - d6)
        return _nrm(_sub(q, _add(a, [w * ac[i] for i in range(3)])))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return _nrm(_sub(q, _add(b, [w * (c[i] - b[i]) for i in range(3)])))
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return _nrm(_sub(q, _add(a, [v * ab[i] + w * ac[i] for i in range(3)])))


# ------------------------------------------------------------------ geometry
def _load_dae(path):
    """COLLADA -> (vertices, triangles). Node matrices are assumed identity;
    every mesh this workspace vendors satisfies that (see the model's
    SOURCE.txt), and a non-identity one would show up as a gross offset."""
    root = ET.parse(path).getroot()
    tag = lambda e: e.tag.split("}")[-1]                   # noqa: E731
    verts, tris = [], []
    for g in root.iter():
        if tag(g) != "geometry":
            continue
        pos, idx = None, None
        for e in g.iter():
            if tag(e) == "float_array" and "positions-array" in (e.get("id") or ""):
                f = [float(x) for x in e.text.split()]
                pos = [f[i:i + 3] for i in range(0, len(f), 3)]
            elif tag(e) == "triangles":
                inputs = [i for i in e if tag(i) == "input"]
                voff = [int(i.get("offset")) for i in inputs
                        if i.get("semantic") == "VERTEX"][0]
                p = [int(x) for x in
                     [x for x in e if tag(x) == "p"][0].text.split()]
                n = len(inputs)
                flat = p[voff::n]
                idx = [flat[i:i + 3] for i in range(0, len(flat), 3)]
        if pos and idx:
            base = len(verts)
            verts.extend(pos)
            tris.extend([[i + base for i in t] for t in idx])
    return verts, tris


def load_model(sdf_path):
    """Parse an SDF into (frame resolver, woody surfaces, leaf surfaces).

    Comments are stripped before parsing: `--` is illegal inside an XML comment
    and Fortress tolerates it, so a model can be Valid to `ign sdf -k` and still
    break expat (the development notes).
    """
    txt = re.sub(r"<!--.*?-->", "", open(sdf_path).read(), flags=re.S)
    model = ET.fromstring(txt).find("model")
    if model is None:
        raise ValueError("no <model> in %s" % sdf_path)

    frames = {}
    for l in model.findall("link"):
        pe = l.find("pose")
        frames[l.get("name")] = ((pe.get("relative_to") if pe is not None else None),
                                 _pose(pe))
    for j in model.findall("joint"):
        pe = j.find("pose")
        rel = (pe.get("relative_to") if pe is not None else None) or j.find("child").text
        frames[j.get("name")] = (rel, _pose(pe))

    root_link, root_pose = None, [0.0, 0.0, 0.0]
    for j in model.findall("joint"):
        if j.find("parent") is not None and j.find("parent").text == "world":
            root_link = j.find("child").text
            # The plant's placement is BAKED into this joint (the world file
            # must not carry an <include><pose>; see the world's own header).
            # Reading it here is what lets world-frame crop geometry be derived
            # instead of transcribed alongside it. See D-44.
            root_pose = _pose(j.find("pose"))[0]
    cache = {}

    def W(name):
        """Pose of `name` in the world-welded root link's frame."""
        if name in (root_link, "__model__", "world", None):
            return ([0.0, 0.0, 0.0], _rpy(0, 0, 0))
        if name in cache:
            return cache[name]
        rel, (p, R) = frames[name]
        P, RR = W(rel)
        cache[name] = (_add(P, _mv(RR, p)), _mm(RR, R))
        return cache[name]

    woody, leafy = [], []
    mdir = os.path.dirname(os.path.abspath(sdf_path))
    for link in model.findall("link"):
        lp, lR = W(link.get("name"))
        for tagname in ("collision", "visual"):
            for g in link.findall(tagname):
                nm = g.get("name", "")
                core = nm.split("lump__", 1)[-1]
                p, R = _pose(g.find("pose"))
                p, R = _add(lp, _mv(lR, p)), _mm(lR, R)
                cyl = g.find("geometry/cylinder")
                mesh = g.find("geometry/mesh")
                if cyl is not None:
                    if not WOODY_PRIM.match(core):
                        continue
                    L = float(cyl.find("length").text)
                    rad = float(cyl.find("radius").text)
                    ax = _mv(R, [0, 0, 1])
                    woody.append(("cyl", core,
                                  _add(p, [-0.5 * L * ax[i] for i in range(3)]),
                                  _add(p, [0.5 * L * ax[i] for i in range(3)]),
                                  rad))
                elif mesh is not None:
                    uri = mesh.find("uri").text
                    is_leaf = bool(LEAF_MESH.search(nm))
                    if not is_leaf and not WOODY_MESH.search(nm):
                        continue
                    rel = uri.split("://", 1)[-1]
                    cand = [os.path.join(mdir, rel.split("/", 1)[-1]),
                            os.path.join(os.path.dirname(mdir), rel)]
                    path = next((c for c in cand if os.path.exists(c)), None)
                    if path is None or not path.endswith(".dae"):
                        continue
                    sc = [1.0, 1.0, 1.0]
                    if mesh.find("scale") is not None:
                        sc = [float(x) for x in mesh.find("scale").text.split()]
                    V, F = _load_dae(path)
                    V = [_add(p, _mv(R, [v[0] * sc[0], v[1] * sc[1], v[2] * sc[2]]))
                         for v in V]
                    (leafy if is_leaf else woody).append(("mesh", nm, V, F, 0.0))
    return W, woody, leafy, root_pose


def nearest_surface(q, surfaces):
    """(signed distance, surface name). Negative = inside a primitive."""
    best = (float("inf"), None)
    for s in surfaces:
        if s[0] == "cyl":
            d, _t = _seg_dist(q, s[2], s[3])
            d -= s[4]
        else:
            V, F = s[2], s[3]
            d = min((_tri_dist(q, V[t[0]], V[t[1]], V[t[2]]) for t in F),
                    default=float("inf"))
        if d < best[0]:
            best = (d, s[1])
    return best


# -------------------------------------------------------------------- check
def check(sdf_path, anchors_path, tol_mm=DEFAULT_TOL_MM, verbose=True):
    """Returns (verdict, detail, rows). verdict is 'PASS'/'FAIL'/'INCONCLUSIVE'."""
    with open(anchors_path) as fh:
        anchors = yaml.safe_load(fh)["fruit_anchors"]
    W, woody, leafy, _root = load_model(sdf_path)

    if not woody:
        return ("INCONCLUSIVE",
                "%s declares NO woody or truss surface (no stem/peduncle/rachis "
                "primitive, no branch mesh), so anchor attachment cannot be "
                "measured. This is NOT a pass: it is exactly the state in which "
                "a plant with every fruit hanging in mid air would go unnoticed."
                % os.path.basename(sdf_path), [])

    rows = []
    for a in anchors:
        jid = a["id"] + "_pj1"
        try:
            root = W(jid)[0]
        except KeyError:
            rows.append((a["id"], None, "joint %s absent from the model" % jid))
            continue
        d, who = nearest_surface(root, woody)
        dl, wl = nearest_surface(root, leafy) if leafy else (float("nan"), "-")
        rows.append((a["id"], d, who, dl, wl))

    missing = [r for r in rows if r[1] is None]
    bad = [r for r in rows if r[1] is not None and r[1] * 1000.0 > tol_mm]
    good = [r for r in rows if r[1] is not None]
    if verbose:
        print("  model   : %s" % sdf_path)
        print("  anchors : %s  (%d)" % (anchors_path, len(anchors)))
        print("  woody/truss surfaces: %d   leaf surfaces: %d (excluded)"
              % (len(woody), len(leafy)))
        print("  %-14s %12s  %-24s %12s" %
              ("anchor", "d_woody_mm", "nearest", "d_leaf_mm"))
        for r in rows:
            if r[1] is None:
                print("  %-14s %12s  %s" % (r[0], "-", r[2]))
            else:
                print("  %-14s %12.2f  %-24s %12.2f%s"
                      % (r[0], r[1] * 1000.0, r[2][:24], r[3] * 1000.0,
                         "   <-- FAIL" if r[1] * 1000.0 > tol_mm else ""))
    if missing:
        return ("FAIL", "%d of %d anchors name a pedicel joint the model does "
                        "not contain" % (len(missing), len(rows)), rows)
    ds = sorted(r[1] * 1000.0 for r in good)
    med = ds[len(ds) // 2] if len(ds) % 2 else (ds[len(ds) // 2 - 1] + ds[len(ds) // 2]) / 2
    stat = ("min %.2f  median %.2f  max %.2f mm against tol %.1f mm"
            % (ds[0], med, ds[-1], tol_mm))
    if bad:
        return ("FAIL",
                "%d of %d pedicel roots are further than %.1f mm from any woody "
                "or truss surface (%s). A fruit whose pedicel starts in clear "
                "air is not attached to the plant, and no result measured on it "
                "describes a plant." % (len(bad), len(rows), tol_mm, stat), rows)
    return ("PASS", "all %d pedicel roots lie on plant structure (%s)"
            % (len(rows), stat), rows)


def anchor_world_positions(sdf_path, anchors_path):
    """id -> WORLD xyz of each fruit centre, resolved through the scaffold's own
    joint chain at zero joint angle, plus the model's baked root pose.

    This is the one place the crop's world geometry is computed. Everything that
    used to restate it -- `scene_geometry.SCENE_CROP_Z`, the reachability counts
    asserted in make_aoc_plant.py's header and in single_plant.yaml -- now asks
    here instead. Those transcriptions were all correct when written and all
    stale by the time they were read.

    RESOLUTION: exact, on the pose text the model declares (15-17 significant
    digits), at the DECLARED rest pose. The pedicel joints are sprung and relax
    under gravity; MEASURED on this scaffold that moves a fruit centre 16-33 mm,
    but almost entirely TANGENTIALLY -- the radial coordinate changes by
    -5.3 .. +4.8 mm and the height by -3.5 .. -14.7 mm. Treat this as the
    spawn geometry, which is what fruit_field hangs fruit at.
    """
    with open(anchors_path) as fh:
        anchors = yaml.safe_load(fh)["fruit_anchors"]
    W, _w, _l, root = load_model(sdf_path)
    out = {}
    for a in anchors:
        p, R = W(a["link"])
        c = _add(p, _mv(R, [float(x) for x in a["offset"]]))
        out[a["id"]] = (_add(root, c), a)
    return out


def crop_band(sdf_path, anchors_path):
    """(lowest, highest) WORLD z at which this scene grows fruit. DERIVED."""
    pos = anchor_world_positions(sdf_path, anchors_path)
    zs = [p[2] for p, _a in pos.values()]
    return min(zs), max(zs)


def check_calyx_attachment(sdf_path, anchors_path, bio_path, tol_mm=1.0, verbose=True):
    """Does every fruit's CALYX -- not its bare centre -- actually meet the
    pedicel tip it hangs from? D-51.

    A fruit's centre is, BY DESIGN, roughly one fruit-radius from the
    pedicel's own end (that is what "a fruit hangs below a pedicel" means);
    measuring centre-to-tip and calling the result a "gap" would flag every
    correctly-attached fruit in the scene. The calyx is the actual anatomical
    attachment feature, so it is what this measures -- at its own declared
    position (`pedicel.fruit_pole_embed_frac` along the fruit's polar
    semi-axis, toward the anchor link's own local +Z) against the pedicel
    tip (`pedicel_length_mm * (1 - abscission_zone_fraction)` below the
    anchor link's origin, along the same axis).

    Returns (verdict, detail, rows); rows are
    (fruit_id, pedicel_tip_xyz, calyx_pole_xyz, gap_mm).
    """
    with open(anchors_path) as fh:
        doc = yaml.safe_load(fh)
    anchors = doc["fruit_anchors"]
    meta = doc.get("meta") or {}
    cultivar = meta.get("cultivar")
    with open(bio_path) as fh:
        bio = yaml.safe_load(fh)
    cul = (bio.get("cultivars") or {}).get(cultivar)
    if cul is None:
        return ("INCONCLUSIVE",
                "anchor table's meta.cultivar=%r is not in %s's cultivars table"
                % (cultivar, bio_path), [])
    embed = bio["pedicel"]["fruit_pole_embed_frac"]
    az = bio["pedicel"]["abscission_zone_fraction"]
    L2 = cul["pedicel_length_mm"] * 1e-3 * (1.0 - az)
    polar_ratio = cul["polar_ratio"]

    W, _w, _l, _root = load_model(sdf_path)
    rows = []
    for a in anchors:
        try:
            p, R = W(a["link"])
        except KeyError:
            rows.append((a["id"], None, None, None))
            continue
        tip = _add(p, _mv(R, [0.0, 0.0, -L2]))
        c = float(a["radius_m"]) * polar_ratio
        calyx_pole = _add(p, _mv(R, [0.0, 0.0, float(a["offset"][2]) + embed * c]))
        gap_mm = _nrm(_sub(calyx_pole, tip)) * 1000.0
        rows.append((a["id"], tip, calyx_pole, gap_mm))

    missing = [r for r in rows if r[1] is None]
    if verbose:
        print("  model   : %s" % sdf_path)
        print("  anchors : %s  (%d)" % (anchors_path, len(anchors)))
        print("  %-14s %-24s %-24s %10s" %
              ("fruit_id", "pedicel_tip_xyz", "calyx_pole_xyz", "gap_mm"))
        for fid, tip, calyx_pole, gap_mm in rows:
            if tip is None:
                print("  %-14s %s" % (fid, "anchor link absent from the model"))
                continue
            print("  %-14s (%+.4f,%+.4f,%+.4f)  (%+.4f,%+.4f,%+.4f)  %10.4f%s"
                  % (fid, tip[0], tip[1], tip[2],
                     calyx_pole[0], calyx_pole[1], calyx_pole[2], gap_mm,
                     "   <-- FAIL" if gap_mm > tol_mm else ""))
    if missing:
        return ("FAIL", "%d of %d anchors name a link the model does not contain"
                % (len(missing), len(rows)), rows)
    bad = [r for r in rows if r[3] > tol_mm]
    if bad:
        return ("FAIL", "%d of %d calyx poles are further than %.1f mm from "
                        "their pedicel tip (worst %.4f mm)"
                % (len(bad), len(rows), tol_mm, max(r[3] for r in rows)), rows)
    worst = max((r[3] for r in rows), default=0.0)
    return ("PASS", "all %d calyx poles meet their pedicel tip (worst %.4f mm "
                    "against tol %.1f mm)" % (len(rows), worst, tol_mm), rows)


def reach_report(sdf_path, anchors_path, base_z, r_min=0.24, r_max=0.32,
                 dz_abs=0.06, marginal_mm=1.0, base_x=0.0, base_y=0.0):
    """Which anchors the sequencer's reach shell accepts. DERIVED, not asserted.

    `base_x`/`base_y` default to 0.0, the arm's historical world position --
    pass the values a launch actually used (see `best_reach_base`) to report
    against a moved base, not the origin.

    Returns (n_reachable, n_total, rows) where each row is
    (id, r_xy, dz, verdict) and verdict is 'reachable' / 'marginal' / 'no'.

    MARGINAL IS A SEPARATE VERDICT ON PURPOSE. p00_t00_f02 misses the radius
    gate by 0.3 mm on this crop; reporting that as a flat 'no' hides the fact
    that the count is one rounding away from changing, and reporting it as a
    'yes' would be false. Both failures have happened in this workspace's
    comments, which is why the counts are no longer written down by hand.
    """
    pos = anchor_world_positions(sdf_path, anchors_path)
    rows = []
    for fid, (p, _a) in sorted(pos.items()):
        r_xy = math.hypot(p[0] - base_x, p[1] - base_y)
        dz = p[2] - base_z
        ok = (r_min <= r_xy <= r_max) and abs(dz) <= dz_abs
        m = marginal_mm * 1e-3
        near = (min(abs(r_xy - r_min), abs(r_xy - r_max)) <= m or
                abs(abs(dz) - dz_abs) <= m)
        rows.append((fid, r_xy, dz, "reachable" if ok else
                     ("marginal" if near else "no")))
    return sum(1 for r in rows if r[3] == "reachable"), len(rows), rows


def best_reach_base(sdf_path, anchors_path, r_min=0.24, r_max=0.32,
                    dz_abs=0.06, xy_margin=0.36, z_step=0.02, xy_step=0.02,
                    refine_step=0.002, fixed_z=None):
    """The (base_x, base_y, base_z) that maximises how many anchors fall in
    the sequencer's reach shell. SOLVED by search, not guessed -- see
    `pick_place.launch.py`'s PART A fix.

    `fixed_z`, if given, pins base_z to that value and searches only (x, y)
    -- use this to respect a base_z_world that is authoritative for reasons
    outside this search (scene_geometry.base_z_world's docstring: it is tied
    to config/single_plant.yaml's declared root pose and to the physical
    pedestal height, not free to move just because a search found a taller
    pedestal admits more fruit).

    The reach shell is a radius-and-height gate around wherever the arm's
    base_link actually is (grasp_sequencer_node._reachable_fruit,
    fruit_field._choose, fruit_ground_truth._reachable all apply the SAME
    test around the SAME point, previously hard-coded to world (0,0,base_z)).
    Placing the arm's origin at the crop's own world origin was therefore
    arbitrary, and on the greenhouse_harvest.world / tomato_plant_aoc crop it
    is provably wrong: MEASURED, base=(0,0,1.00) admits 0 of 112 anchors.

    METHOD: the radius test does not depend on z and the height test does not
    depend on (x,y), so for each candidate base_z the anchors within the
    height slab are found first, and only that subset is grid-searched over
    (x,y) for the (x,y) covered by the most of them within the annulus. A
    local grid refine around the coarse optimum tightens the answer. This is
    an exhaustive search over the declared step sizes, not a heuristic, and
    the defaults finish in ~2 s against a 112-anchor crop.

    Returns (base_x, base_y, base_z, n_reachable, n_total).
    """
    pos = anchor_world_positions(sdf_path, anchors_path)
    pts = [p for _fid, (p, _a) in pos.items()]
    if not pts:
        raise RuntimeError("best_reach_base: no anchors in %s" % anchors_path)
    zs = [p[2] for p in pts]

    def count(bx, by, bz):
        return sum(1 for x, y, z in pts
                   if r_min <= math.hypot(x - bx, y - by) <= r_max
                   and abs(z - bz) <= dz_abs)

    def best_xy(slab, step, margin):
        xs = [x for x, _y in slab]
        ys = [y for _x, y in slab]
        best = (-1, (0.0, 0.0))
        bx = min(xs) - margin
        while bx <= max(xs) + margin:
            by = min(ys) - margin
            while by <= max(ys) + margin:
                n = sum(1 for x, y in slab
                        if r_min <= math.hypot(x - bx, y - by) <= r_max)
                if n > best[0]:
                    best = (n, (bx, by))
                by += step
            bx += step
        return best

    if fixed_z is not None:
        slab = [(x, y) for x, y, zz in pts if abs(zz - fixed_z) <= dz_abs]
        n0, (bx0, by0) = best_xy(slab, xy_step, xy_margin) if slab else (0, (0.0, 0.0))
        bz0 = fixed_z
    else:
        best = (-1, (0.0, 0.0, 0.0))
        z = min(zs) - 0.1
        while z <= max(zs) + 0.1:
            slab = [(x, y) for x, y, zz in pts if abs(zz - z) <= dz_abs]
            if slab:
                n, (bx, by) = best_xy(slab, xy_step, xy_margin)
                if n > best[0]:
                    best = (n, (bx, by, z))
            z += z_step
        n0, (bx0, by0, bz0) = best

    best2 = (-1, (bx0, by0, bz0))
    z_lo = bz0 if fixed_z is not None else bz0 - z_step
    z_hi = bz0 if fixed_z is not None else bz0 + z_step
    zz = z_lo
    while zz <= z_hi + 1e-9:
        xx = bx0 - xy_step
        while xx <= bx0 + xy_step + 1e-9:
            yy = by0 - xy_step
            while yy <= by0 + xy_step + 1e-9:
                n = count(xx, yy, zz)
                if n > best2[0]:
                    best2 = (n, (xx, yy, zz))
                yy += refine_step
            xx += refine_step
        zz += refine_step

    n, (bx, by, bz) = best2
    return bx, by, bz, n, len(pts)


def _resolve_bio_path(sim_share):
    """tomato_biophysics.yaml -- via ament (the correct answer whenever ROS 2
    is sourced) or, failing that, the sibling source directory this repo
    always keeps `tomato_plantation_description` in (dev-tool invocation,
    e.g. `--pkg` pointing at a source checkout rather than `install/`)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory("tomato_plantation_description"),
                         "config", "tomato_biophysics.yaml")
        if os.path.exists(p):
            return p
    except Exception:                                          # noqa: BLE001
        pass
    sibling = os.path.normpath(os.path.join(
        sim_share, "..", "tomato_plantation_description",
        "config", "tomato_biophysics.yaml"))
    return sibling if os.path.exists(sibling) else None


def scene_pairs(pkg_share):
    """(label, model.sdf, anchors.yaml) for every scene this package ships."""
    m = lambda *p: os.path.join(pkg_share, *p)             # noqa: E731
    return [("bio / single_plant (harvest_bench.world)",
             m("models", "single_plant", "model.sdf"),
             m("config", "fruit_anchors.yaml")),
            ("bio / tomato_plant_aoc (greenhouse_harvest.world)",
             m("models", "tomato_plant_aoc", "model.sdf"),
             m("config", "fruit_anchors_aoc.yaml"))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model.sdf (default: every scene)")
    ap.add_argument("--anchors", help="fruit_anchors yaml")
    ap.add_argument("--pkg", default=None,
                    help="package share/source dir holding models/ and config/")
    ap.add_argument("--tol-mm", type=float, default=DEFAULT_TOL_MM)
    args = ap.parse_args(argv)

    if args.pkg:
        share = args.pkg
    else:
        share = os.path.normpath(os.path.join(os.path.dirname(
            os.path.abspath(__file__)), ".."))
        if not os.path.isdir(os.path.join(share, "models")):
            from ament_index_python.packages import get_package_share_directory
            share = get_package_share_directory("ua_ibvs_sim")

    pairs = ([("(explicit)", args.model, args.anchors)] if args.model
             else scene_pairs(share))
    worst = 0
    for label, sdf, anc in pairs:
        print("\n=== anchor attachment: %s ===" % label)
        if not (os.path.exists(sdf) and os.path.exists(anc)):
            print("  SKIP: missing %s" % (sdf if not os.path.exists(sdf) else anc))
            continue
        verdict, detail, _rows = check(sdf, anc, args.tol_mm)
        print("  %s  %s" % (verdict, detail))
        worst = max(worst, {"PASS": 0, "INCONCLUSIVE": 2, "FAIL": 1}[verdict])

        print("\n--- calyx attachment: %s (D-51) ---" % label)
        bio_path = _resolve_bio_path(share)
        if bio_path is None:
            print("  SKIP: could not locate tomato_biophysics.yaml")
        else:
            cverdict, cdetail, _crows = check_calyx_attachment(
                sdf, anc, bio_path, args.tol_mm)
            print("  %s  %s" % (cverdict, cdetail))
            worst = max(worst, {"PASS": 0, "INCONCLUSIVE": 2, "FAIL": 1}[cverdict])
    return worst


if __name__ == "__main__":
    sys.exit(main())
