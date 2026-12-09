"""A START POSE THAT IS CLEAR OF THE CANOPY AND LOOKING AT THE CROP.

    from ua_ibvs_sim import approach_pose as AP
    rep = AP.evaluate(sdf, anchors, sim_pkg, base_xyz, q)      # one pose
    q, rep = AP.best_approach_q(sdf, anchors, sim_pkg, base_xyz)  # search

WHY THIS EXISTS. `scene_geometry.base_xyz_world` (D-54/D-56) moves the BASE to
maximise outer-surface fruit, evaluated at one fixed arm configuration -- the
`nominal_q` in sim_params.yaml. That configuration was derived for a different
mounting and is carried verbatim; its own comment says so:

    "It transfers verbatim only because base_z_world = 0.38 reproduces the
     base-frame geometry it was derived for."

base_z_world is no longer 0.38 on the greenhouse scene -- it is DERIVED, and
MEASURED at 0.3079 for scene=bio / greenhouse_harvest.world. So the placement
search optimises the base against an arm pose that nothing has re-checked
against the canopy it now starts inside.

WHAT IT MEASURES, at the nominal_q this module defaults to reproducing:

    jaw_center_link      world (0.3965, -0.0727, 0.3533)
    nearest canopy face  0.0330 m from the jaw          <- INSIDE the foliage
    nearest fruit centre 0.0828 m from the jaw
    outer-surface fruit  5 of 112

THE GRIPPER IS NOT BLOCKED, AND THAT DISTINCTION IS THE POINT. The greenhouse
plant carries 248 <visual> elements and 19 <collision> ones, so the leaves are
visual-only: DART cannot stop the arm on a leaf, and the arm does in fact
reach the pose it is commanded to (home_pose_node logs `home reached: worst
joint error 0.0001 rad` on every recent run). What the foliage does is stand
between the camera and the fruit. So the constraint this module enforces is
SIGHT-LINE clearance and camera coverage, and the jaw clearance term is kept
as a physical-plausibility guard for the day a collision mesh is added -- not
as an explanation of a stall that the logs do not show.

METHOD. The same joint chain `camera_fk` walks and the same occluder set
`canopy_visibility` builds, swept over the three joints that carry the
gripper. Every candidate is scored by `canopy_visibility.classify`, so the
approach pose and the base placement are optimising THE SAME objective and
cannot drift apart.
"""
import os

import numpy as np

from ua_ibvs_sim import anchor_attachment as AA
from ua_ibvs_sim import camera_fk
from ua_ibvs_sim import canopy_visibility as CV
from visual_servo_core import urdf_limits as _urdf_limits

#: Frames whose clearance from the canopy is checked. The gripper's own
#: extent, read from the chain rather than approximated by a radius.
GRIPPER_FRAMES = ("jaw_center_link", "left_finger_link", "right_finger_link",
                  "wrist_rot_link")

#: Travel each swept joint is allowed, READ from the URDF <limit> blocks in
#: potato_arm.urdf.xacro (readiness T1.6; this was a hand copy), so a limit
#: change moves the search with it; the search refuses to leave them.
_SWEPT = ("base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot")
JOINT_LIMITS = {n: tuple(b) for n, b in zip(_SWEPT, _urdf_limits.bounds(_SWEPT))}

#: Minimum distance from any GRIPPER_FRAMES origin to the canopy's own
#: geometry for a pose to be called clear, in metres. 0.05 m is one fruit
#: diameter on this cultivar -- the gap that lets the jaw close on a fruit
#: without the closing motion sweeping through a leaf first.
DEFAULT_CLEARANCE_M = 0.05


def triangle_index(tri):
    """(centroids, circumradii) for a triangle set, computed once.

    The prefilter `_min_triangle_distance` uses to avoid running the exact
    point-to-triangle test against all 27126 of the greenhouse plant's
    triangles for every candidate pose. Cheap to build, reusable across a
    whole sweep.
    """
    tri = np.asarray(tri, float)
    if not len(tri):
        return np.zeros((0, 3)), np.zeros(0)
    cen = tri.mean(axis=1)
    rad = np.linalg.norm(tri - cen[:, None, :], axis=2).max(axis=1)
    return cen, rad


def _min_triangle_distance(p, tri, index=None):
    """Exact minimum distance from `p` to the triangle set.

    EXACT, despite the prefilter, and the bound is what makes that true. For a
    triangle with centroid c and circumradius R, every point on it satisfies

        |c - p| - R  <=  distance(p, triangle)  <=  |c - p| + R

    so U = min over t of (|c_t - p| + R_t) is an upper bound on the true
    minimum, and any triangle whose LOWER bound exceeds U cannot be the
    nearest. Discarding those changes no answer; it only stops the exact test
    running on geometry that provably cannot win. MEASURED on the greenhouse
    plant: 27126 triangles down to a handful, `clearance` 0.182 s -> well
    under 0.01 s, with the returned distance identical.
    """
    if not len(tri):
        return float("inf")
    cen, rad = index if index is not None else triangle_index(tri)
    d_cen = np.linalg.norm(cen - p[None, :], axis=1)
    upper = float((d_cen + rad).min())
    keep = (d_cen - rad) <= upper
    return float(_closest_point_on_triangles(p, tri[keep]).min())


def _closest_point_on_triangles(p, tri):
    """Distance from point `p` to each triangle, exactly (not to its vertices).

    Vertex distance is an UPPER bound and would call a pose clear that is
    sitting on the middle of a leaf, which is the one error this must not
    make. Standard region-based closest-point-on-triangle, vectorised over the
    whole occluder set at once (27126 triangles on the greenhouse plant).
    """
    a, b, c = tri[:, 0, :], tri[:, 1, :], tri[:, 2, :]
    ab, ac, ap = b - a, c - a, p[None, :] - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ab = np.where(d1 - d3 != 0, d1 / (d1 - d3), 0.0)
        v_ac = np.where(d2 - d6 != 0, d2 / (d2 - d6), 0.0)
        w_bc = np.where((d4 - d3) + (d5 - d6) != 0,
                        (d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0)
        inv = np.where(denom != 0, 1.0 / denom, 0.0)
    v_in, w_in = vb * inv, vc * inv
    q = a + v_in[:, None] * ab + w_in[:, None] * ac          # face region
    # Vertex and edge regions, applied in the order the algorithm requires.
    q = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
    q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
    q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
    m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    q = np.where(m_ab[:, None], a + np.clip(v_ab, 0, 1)[:, None] * ab, q)
    m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    q = np.where(m_ac[:, None], a + np.clip(v_ac, 0, 1)[:, None] * ac, q)
    m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    q = np.where(m_bc[:, None], b + np.clip(w_bc, 0, 1)[:, None] * (c - b), q)
    return np.linalg.norm(q - p[None, :], axis=1)


def clearance(urdf, q, base_xyz, occ, frames=GRIPPER_FRAMES, tri_index=None):
    """(min distance from the gripper to the canopy, the frame that is closest).

    Distances are to the canopy's TRIANGLES, CYLINDERS and FRUIT SPHERES -- the
    same occluder set `canopy_visibility` ray-casts against, so "clear" here
    and "unoccluded" there are statements about one geometry.
    """
    base = np.asarray(base_xyz, float)
    tri = occ.get("tri")
    cyl = occ.get("cyl")
    sph = occ.get("sph")
    best, best_frame = float("inf"), None
    for f in frames:
        try:
            rel, _fwd, _R = camera_fk.fk(urdf, f, q)
        except RuntimeError:
            continue                       # frame absent on this arm variant
        p = base + rel
        d = float("inf")
        if tri is not None and len(tri):
            d = min(d, _min_triangle_distance(p, tri, tri_index))
        if sph is not None and len(sph):
            s = np.asarray(sph, float)
            d = min(d, float(np.min(np.linalg.norm(s[:, :3] - p, axis=1)
                                    - s[:, 3])))
        if cyl is not None and len(cyl):
            # Segment-to-point, then subtract the radius. cyl rows are
            # (p0, p1, r) as canopy_visibility.load_occluders builds them.
            C = np.asarray(cyl, float)
            p0, p1, r = C[:, 0:3], C[:, 3:6], C[:, 6]
            ab = p1 - p0
            t = np.clip(np.einsum("ij,ij->i", p[None, :] - p0, ab)
                        / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12),
                        0.0, 1.0)
            d = min(d, float(np.min(np.linalg.norm(
                p0 + t[:, None] * ab - p[None, :], axis=1) - r)))
        if d < best:
            best, best_frame = d, f
    return best, best_frame


def evaluate(sdf_path, anchors_path, sim_pkg, base_xyz, q,
             occ=None, urdf=None):
    """Everything that decides whether `q` is a usable approach pose."""
    urdf = urdf if urdf is not None else camera_fk.render_urdf(sim_pkg)
    occ = occ if occ is not None else CV.load_occluders(sdf_path)
    rep = CV.classify(sdf_path, anchors_path, sim_pkg, base_xyz,
                      occ=occ, urdf=urdf, home_q=q)
    c = CV.counts(rep)
    clr, frame = clearance(urdf, q, base_xyz, occ)
    jaw_rel, _f, _R = camera_fk.fk(urdf, "jaw_center_link", q)
    c["clearance_m"] = clr
    c["clearance_frame"] = frame
    c["jaw_world"] = (np.asarray(base_xyz, float) + jaw_rel).tolist()
    return c


def _in_limits(name, v):
    lo, hi = JOINT_LIMITS[name]
    return lo <= v <= hi


def best_approach_q(sdf_path, anchors_path, sim_pkg, base_xyz,
                    around=None, span=0.45, steps=7,
                    clearance_m=DEFAULT_CLEARANCE_M, sweep=None, log=None):
    """The approach pose: most outer-surface fruit, subject to being clear.

    Searches `sweep` (default the three joints that carry the gripper) over
    +/- `span` rad about `around` (default sim_params' nominal_q), on a grid of
    `steps` per joint, keeping only poses whose gripper clears the canopy by
    `clearance_m`. Ties break toward the SMALLEST joint-space move from
    `around`, so the result stays as close to the documented baseline as the
    constraint allows and a reader can see what changed and why.

    Returns (q_dict, report). Raises if nothing clears -- refusing to return a
    pose that violates the constraint it was asked to enforce, rather than
    quietly returning the best of a bad set.
    """
    urdf = camera_fk.render_urdf(sim_pkg)
    occ = CV.load_occluders(sdf_path)
    # HOISTED OUT OF THE LOOP, both of them. Neither depends on the pose being
    # scored, and leaving them inside cost this search 38 s of re-parsing the
    # plant SDF and a full 27126-triangle distance pass per candidate. See
    # `_min_triangle_distance` and `CV.classify`'s `anchors` argument.
    tri_idx = triangle_index(occ.get("tri"))
    anchors = AA.anchor_world_positions(sdf_path, anchors_path)
    around = dict(around if around is not None
                  else camera_fk.default_home_q(sim_pkg))
    sweep = list(sweep if sweep is not None
                 else ("base_y", "shoulder_y", "elbow_y"))
    grids = []
    for j in sweep:
        lo, hi = JOINT_LIMITS[j]
        g = np.clip(np.linspace(around[j] - span, around[j] + span, steps),
                    lo, hi)
        grids.append(sorted(set(round(float(x), 6) for x in g)))
    best = None
    n_tested = n_clear = 0
    for combo in _product(grids):
        q = dict(around)
        q.update(dict(zip(sweep, combo)))
        if not all(_in_limits(j, q[j]) for j in sweep):
            continue
        n_tested += 1
        clr, frame = clearance(urdf, q, base_xyz, occ, tri_index=tri_idx)
        if clr < clearance_m:
            continue
        n_clear += 1
        rep = CV.classify(sdf_path, anchors_path, sim_pkg, base_xyz,
                          occ=occ, urdf=urdf, home_q=q, anchors=anchors)
        c = CV.counts(rep)
        move = sum((q[j] - around[j]) ** 2 for j in sweep)
        key = (-c["outer"], -c["reach_fov"], -c["visible"], move)
        if best is None or key < best[0]:
            c["clearance_m"] = clr
            c["clearance_frame"] = frame
            best = (key, dict(q), c)
    if best is None:
        raise RuntimeError(
            "approach_pose: no pose in the swept range clears the canopy by "
            "%.3f m (tested %d of the grid over %s, span %.2f rad). Widen "
            "`span`, lower `clearance_m`, or move the base -- but do not "
            "start the arm inside the foliage." % (clearance_m, n_tested,
                                                   ", ".join(sweep), span))
    _key, q, c = best
    if log is not None:
        log("approach_pose: q=%s clearance=%.4f m (%s), outer=%d reach+fov=%d "
            "visible=%d of %d anchors; %d of %d swept poses cleared %.3f m"
            % ({k: round(v, 4) for k, v in q.items()}, c["clearance_m"],
               c["clearance_frame"], c["outer"], c["reach_fov"], c["visible"],
               c["n"], n_clear, n_tested, clearance_m))
    return q, c


def _product(grids):
    out = [()]
    for g in grids:
        out = [t + (x,) for t in out for x in g]
    return out


def q_list(q):
    """`q` as the 5-vector the launch, home_pose_node and sim_params use.

    ONE spelling of the order, taken from camera_fk.default_home_q's own
    naming so the two cannot disagree.
    """
    return [float(q[n]) for n in ("base_z", "base_y", "shoulder_y",
                                  "elbow_y", "wrist_rot")]


def main(argv=None):
    """Report the current pose and the derived one, side by side."""
    import sys
    from ament_index_python.packages import get_package_share_directory
    from ua_ibvs_sim import scene_geometry as SG

    argv = list(sys.argv[1:] if argv is None else argv)
    scene = argv[0] if argv else "bio"
    world = argv[1] if len(argv) > 1 else "greenhouse_harvest.world"
    share = get_package_share_directory("ua_ibvs_sim")
    base = SG.base_xyz_world(scene, "potato_arm", world)
    plant, anchors = SG._WORLD_PLANT[world]
    sdf = os.path.join(share, "models", plant, "model.sdf")
    anc = os.path.join(share, "config", anchors)

    nominal = camera_fk.default_home_q(share)
    print("base = (%.4f, %.4f, %.4f)  scene=%s world=%s" % (base + (scene, world)))
    print("\nBASELINE nominal_q %s" % {k: round(v, 4) for k, v in nominal.items()})
    c0 = evaluate(sdf, anc, share, base, nominal)
    print("   jaw world (%.4f, %.4f, %.4f)  clearance %.4f m (%s)"
          % (c0["jaw_world"][0], c0["jaw_world"][1], c0["jaw_world"][2],
             c0["clearance_m"], c0["clearance_frame"]))
    print("   outer=%d reach+fov=%d visible=%d in_fov=%d of %d"
          % (c0["outer"], c0["reach_fov"], c0["visible"], c0["in_fov"], c0["n"]))

    q, c = best_approach_q(sdf, anc, share, base, log=print)
    print("\nDERIVED approach q %s" % {k: round(v, 4) for k, v in q.items()})
    print("   jaw world (%.4f, %.4f, %.4f)"
          % tuple(evaluate(sdf, anc, share, base, q)["jaw_world"]))
    print("   outer=%d reach+fov=%d visible=%d in_fov=%d of %d  clearance %.4f m"
          % (c["outer"], c["reach_fov"], c["visible"], c["in_fov"], c["n"],
             c["clearance_m"]))
    print("\nas a 5-vector: %s" % [round(x, 4) for x in q_list(q)])


if __name__ == "__main__":
    main()
