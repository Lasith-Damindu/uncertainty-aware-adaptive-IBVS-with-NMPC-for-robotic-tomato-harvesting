"""Traversal map: a joint-space roadmap of the arm's free space, and the
least-cost path on it (Dijkstra), for the transit legs (D-84).

WHAT IT REPLACES. The transit legs were hand-built sequences, each added after
a measured collision: retract, then turn (D-73); lift, then turn (D-77); rim,
then descend (#19). Each is a fixed answer to one obstacle seen once. The map
holds the obstacles themselves, so the route is computed, not remembered.

THE MAP. A regular lattice over the four positioning joints inside LIMITS less
a margin. Each node carries two clearances between the arm's collision bodies
(the URDF's own primitives, covered by spheres) and its surroundings.
HARD -- what the simulator, and a real row, would stop the arm on:
  * the scene SDF's COLLISION geometry (stem internodes, the greenhouse
    structure), sampled to a point cloud,
  * the robot's fixed bodies (the base-mounted bucket's floor and walls),
  * the pedestal under base_link.
SOFT -- the scene's VISUAL surfaces (the leaf meshes, which have no collision
element): the arm can pass through them and the home pose itself sits 25 mm
from one (D-74), so they cannot forbid a pose; they make it dearer.
The arm's own links are NOT tested against each other: the URDF's collision
boxes overlap at the folded home pose (shoulder_y_link and elbow_y_link with
base_z_link; MEASURED 2026-11-10 with search_motion's exact primitive test),
so that test refuses poses the arm works in every run. LIMITS bound the fold.
A node is free when that clearance is >= hard_m. Edges join lattice neighbours
(all 80 of the 3^4 - 1 offsets, so diagonal joint moves are edges too).

THE COST. All joints move at once and each is capped at the same rate, so the
time of a straight joint-space move is the Chebyshev length
max_i |dq_i| / vmax. An edge costs

    t = (max_i |dq_i| + eps * sum_i |dq_i|) / vmax * (1 + w * pen)

with pen = min(((soft_m - d) / soft_m)^2, pen_max) for d = the smaller of the
hard and the soft clearance when it is below soft_m, the mean of the edge's
two nodes. eps breaks ties toward moving fewer joints. Weights
are positive, so Dijkstra is exact; test_transit_map checks it against
Bellman-Ford on the same graph.

LAZY EDGE CHECK. A lattice step moves the jaw several centimetres, more than a
bucket wall is thick, so an edge between two free nodes is not known free. The
winning path is sampled densely; an edge that fails is removed and the search
repeated (lazy collision checking). The path is then shortcut (straight
joint-space segments that are free and no dearer) and retimed without stops.

WHAT IT IS NOT. It is a static map of the plant model at rest plus spheres
passed per query (fruit the detector reported, the carried fruit). It does not
see leaves that moved, and it is not ground truth of fruit poses.
"""
import hashlib
import math
import os

import numpy as np

try:                                              # scipy is in the container
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra as _sp_dijkstra
    from scipy.spatial import cKDTree
except Exception:                                 # noqa: BLE001
    csr_matrix = _sp_dijkstra = cKDTree = None

#: weight that removes an edge without changing the matrix structure
BLOCKED = 1.0e9


# --------------------------------------------------------------- geometry
def cover_spheres(ext, cyl, sphere, floor_m=0.012, fat=1.15, pitch=0.75):
    """Spheres covering a URDF primitive, in its own frame: (centres, radii).

    Cylinder (axis z): pieces along the axis, as search_motion's guard. Box:
    spheres of radius fat * s (s = its shortest half-extent, not below
    floor_m) on a grid over its two longer axes, no more than pitch * s apart
    and inset pitch * s from the ends. A sphere of radius fat * s covers a
    disc of radius s * sqrt(fat^2 - 1) = 0.57 s on a face one s away, and a
    square grid of pitch 0.75 s has half-diagonal 0.53 s, so the two large
    faces are covered between the outermost centres. The cover is
    (fat - 1) * s fatter than those faces and (fat - pitch) * s longer than
    the box at its ends -- 4.5 mm and 12 mm on the gripper body (s = 30 mm).
    A circumscribed cover (every cell's diagonal) was 16 mm fat all round
    and closed the bucket's mouth to the gripper.
    """
    ext = np.asarray(ext, float)
    if sphere:
        return np.zeros((1, 3)), np.array([float(ext[0])])
    if cyl:
        r, hl = float(ext[0]), float(ext[2])
        n = max(1, int(math.ceil(2.0 * hl / max(r, floor_m))))
        dz = 2.0 * hl / n
        c = np.array([[0.0, 0.0, -hl + (k + 0.5) * dz] for k in range(n)])
        return c, np.full(n, math.hypot(r, dz / 2.0))
    order = np.argsort(ext)                       # small, mid, long
    s = max(float(ext[order[0]]), floor_m)

    def line(half):
        reach = max(0.0, half - pitch * s)
        if reach <= 0.0:
            return np.zeros(1)
        return np.linspace(-reach, reach, int(math.ceil(2.0 * reach / (pitch * s))) + 1)
    c = []
    for a in line(float(ext[order[1]])):
        for b in line(float(ext[order[2]])):
            p = np.zeros(3)
            p[order[1]], p[order[2]] = a, b
            c.append(p)
    return np.array(c), np.full(len(c), fat * s)


def box_distance(p, T, ext):
    """Signed distance from points p (N,3) to an oriented box (pose T, half
    extents ext): negative inside."""
    q = (np.asarray(p, float) - T[:3, 3]) @ T[:3, :3]
    d = np.abs(q) - np.asarray(ext, float)
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside + inside


def sample_triangles(tri, spacing):
    """Points on a triangle set no farther apart than about `spacing`."""
    tri = np.asarray(tri, float)
    if not len(tri):
        return np.zeros((0, 3))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    longest = np.maximum.reduce([np.linalg.norm(b - a, axis=1),
                                 np.linalg.norm(c - b, axis=1),
                                 np.linalg.norm(a - c, axis=1)])
    out = [tri.reshape(-1, 3), tri.mean(axis=1)]
    n = np.ceil(longest / spacing).astype(int)
    for k in np.unique(n[n > 1]):
        sel = n == k
        u, v = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = (u + v) <= k
        u, v = u[keep] / k, v[keep] / k
        w = 1.0 - u - v
        out.append((a[sel][:, None, :] * w[None, :, None]
                    + b[sel][:, None, :] * u[None, :, None]
                    + c[sel][:, None, :] * v[None, :, None]).reshape(-1, 3))
    return np.vstack(out)


def sample_cylinders(cyl, spacing):
    """Points on the surfaces of capsule-like cylinders [a, b, r]."""
    out = []
    for ax, ay, az, bx, by, bz, r in np.asarray(cyl, float).reshape(-1, 7):
        a, b = np.array([ax, ay, az]), np.array([bx, by, bz])
        L = float(np.linalg.norm(b - a))
        u = (b - a) / L if L > 1e-9 else np.array([0.0, 0.0, 1.0])
        e1 = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(u, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        na = max(6, int(math.ceil(2.0 * math.pi * r / spacing)))
        nl = max(1, int(math.ceil(L / spacing)))
        ang = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
        ring = r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
        for k in range(nl + 1):
            out.append(a + u * (L * k / nl) + ring)
        out.append(np.array([a, b]))
    return np.vstack(out) if out else np.zeros((0, 3))


class Body:
    """The arm's moving collision bodies as spheres, from the guard's URDF
    shapes (search_motion.CollisionGuard): shapes + transforms(q)."""

    def __init__(self, shapes, groups, adjacent, transforms, joint_names,
                 fixed_group="base_link", skip_links=("base_z_link",)):
        self.shapes, self.groups, self.adjacent = shapes, groups, adjacent
        self.transforms, self.joint_names = transforms, list(joint_names)
        self.fixed_group = fixed_group
        self.moving = []          # (link, T_shape, centres_local, radii)
        self.static = []          # (link, T_shape, ext, cyl, sphere)
        # a fixed body's shape sits at its LINK's pose (the bucket is mounted
        # off the base origin by its joint), which no joint value changes
        fixed_pose = transforms(np.zeros(len(self.joint_names)))
        for name, T, ext, cyl, sphere in shapes:
            if groups.get(name) == fixed_group:
                self.static.append((name, fixed_pose[name] @ T, np.asarray(ext, float),
                                    cyl, sphere))
            elif name not in skip_links:
                c, r = cover_spheres(ext, cyl, sphere)
                self.moving.append((name, T, c, r))
        self.radii = np.concatenate([m[3] for m in self.moving])
        self.links = sum(([m[0]] * len(m[3]) for m in self.moving), [])

    def spheres(self, q, carry_r=0.0, jaw=None):
        """Sphere centres (S,3) in base_link at joint pose q (5 values; a
        4-vector gets roll 0). carry_r > 0 appends the carried fruit at jaw."""
        q = np.asarray(q, float)
        q5 = q if q.size >= 5 else np.r_[q[:4], 0.0]
        poses = self.transforms(q5)
        out = []
        for name, T, c, _ in self.moving:
            M = poses[name] @ T
            out.append(c @ M[:3, :3].T + M[:3, 3])
        c = np.vstack(out)
        if carry_r > 0.0 and jaw is not None:
            c = np.vstack([c, np.asarray(jaw, float)[None, :]])
        return c


# ------------------------------------------------------------------ the map
class TransitMap:
    """Lattice roadmap + clearance model. Build once per scene; query per leg."""

    def __init__(self, body, limits, jaw_fn, self_collision_fn=None,
                 cloud=None, pedestal=None, steps=(21, 13, 16, 13),
                 limit_margin=0.03, hard_m=0.0, soft_m=0.04, soft_w=3.0,
                 eps=0.05, vmax=0.8, cloud_radius_m=0.80, soft_cloud=None,
                 pen_max=4.0, relax_span=0.25):
        if cKDTree is None:
            raise RuntimeError("transit map needs scipy")
        self.body, self.jaw_fn, self.self_collision_fn = body, jaw_fn, self_collision_fn
        self.hard_m, self.soft_m, self.soft_w = float(hard_m), float(soft_m), float(soft_w)
        self.eps, self.vmax = float(eps), float(vmax)
        lim = np.asarray(limits, float)[:4]
        self.lo, self.hi = lim[:, 0] + limit_margin, lim[:, 1] - limit_margin
        self.axes = [np.linspace(self.lo[i], self.hi[i], int(steps[i])) for i in range(4)]
        self.shape = tuple(len(a) for a in self.axes)
        self.n = int(np.prod(self.shape))
        cloud = np.zeros((0, 3)) if cloud is None else np.asarray(cloud, float)
        if len(cloud):
            cloud = cloud[np.linalg.norm(cloud, axis=1) <= cloud_radius_m]
        self.cloud = cloud
        self.tree = cKDTree(cloud) if len(cloud) else None
        soft_cloud = np.zeros((0, 3)) if soft_cloud is None else np.asarray(soft_cloud, float)
        if len(soft_cloud):
            soft_cloud = soft_cloud[np.linalg.norm(soft_cloud, axis=1) <= cloud_radius_m]
        self.soft_cloud = soft_cloud
        self.soft_tree = cKDTree(soft_cloud) if len(soft_cloud) else None
        self.pen_max = float(pen_max)
        # how far (rad, Chebyshev) from a leg's start / goal the path may still
        # hold that end's own, sub-hard_m clearance
        self.relax_span = float(relax_span)
        self.clear_soft = None     # (n,) node clearance to the soft surfaces, m
        # pedestal: (centre, half extents) axis-aligned in base_link, or None
        self.pedestal = pedestal
        self.clear = None          # (n,) node clearance, m
        self.node_c = None         # (n, S, 3) body sphere centres per node
        self.node_jaw = None       # (n, 3) jaw centre per node
        self.jaw_d = None          # (n,) jaw-centre distance to static obstacles
        self.data = self.indices = self.indptr = None
        self.stats = {}

    # ------------------------------------------------------------ clearance
    def clearance_points(self, c, r, with_static=True):
        """Smallest (distance - radius) of spheres (c, r) to the plant cloud,
        the fixed bodies and the pedestal; per sphere."""
        d = np.full(len(c), np.inf)
        if self.tree is not None:
            dist, _ = self.tree.query(c, k=1, distance_upper_bound=float(r.max()) + self.soft_m + 0.02)
            d = np.minimum(d, dist - r)
        if with_static:
            for _, T, ext, cyl, sphere in self.body.static:
                if cyl or sphere:
                    continue                      # base_link's own column
                d = np.minimum(d, box_distance(c, T, ext) - r)
            if self.pedestal is not None:
                T = np.eye(4)
                T[:3, 3] = self.pedestal[0]
                d = np.minimum(d, box_distance(c, T, self.pedestal[1]) - r)
        return d

    def soft_points(self, c, r):
        """(distance - radius) of spheres to the soft (visual-only) surfaces;
        +inf beyond soft_m."""
        if self.soft_tree is None:
            return np.full(len(c), np.inf)
        dist, _ = self.soft_tree.query(c, k=1, distance_upper_bound=float(r.max()) + self.soft_m + 0.02)
        return dist - r

    def clearance2(self, q, spheres=None, carry_r=0.0):
        """(hard clearance, clearance the penalty uses) at q."""
        q = np.asarray(q, float)
        jaw = self.jaw_fn(q[:4]) if carry_r > 0.0 else None
        c = self.body.spheres(q, carry_r, jaw)
        r = self.body.radii if jaw is None else np.r_[self.body.radii, carry_r]
        d = self.clearance_points(c, r)
        if spheres is not None and len(spheres):
            sc = np.array([s[0] for s in spheres], float)
            sr = np.array([s[1] for s in spheres], float)
            dd = np.linalg.norm(c[:, None, :] - sc[None, :, :], axis=2) - r[:, None] - sr[None, :]
            d = np.minimum(d, dd.min(axis=1))
        hard = float(d.min())
        return hard, min(hard, float(self.soft_points(c, r).min()))

    def clearance(self, q, spheres=None, carry_r=0.0, detail=False, check_self=True):
        """Clearance of the arm at q (m), including optional obstacle spheres
        [(centre, radius), ...] and the carried fruit of radius carry_r."""
        q = np.asarray(q, float)
        jaw = self.jaw_fn(q[:4]) if carry_r > 0.0 else None
        c = self.body.spheres(q, carry_r, jaw)
        r = self.body.radii if jaw is None else np.r_[self.body.radii, carry_r]
        d = self.clearance_points(c, r)
        if spheres is not None and len(spheres):
            sc = np.array([s[0] for s in spheres], float)
            sr = np.array([s[1] for s in spheres], float)
            dd = np.linalg.norm(c[:, None, :] - sc[None, :, :], axis=2) - r[:, None] - sr[None, :]
            d = np.minimum(d, dd.min(axis=1))
        i = int(np.argmin(d))
        if check_self and self.self_collision_fn is not None and self.self_collision_fn(q):
            return (-1.0, "self") if detail else -1.0
        if detail:
            links = self.body.links + (["carried fruit"] if jaw is not None else [])
            return float(d[i]), links[i]
        return float(d[i])

    # ---------------------------------------------------------------- build
    def node_q(self, idx):
        i = np.unravel_index(np.asarray(idx), self.shape)
        return np.stack([self.axes[k][i[k]] for k in range(4)], axis=-1)

    def build(self, yaw_pose=None):
        """Clearance of every node, then the edge list.

        The body spheres are computed once per (q2, q3, q4) at q1 = 0 and
        rotated about base_z for each q1 (exact: base_z is the first joint, a
        rotation about a fixed axis; yaw_pose(q1) returns its 4x4, default a
        rotation about base_link z)."""
        n1, n2, n3, n4 = self.shape
        S = len(self.body.radii)
        planar = np.zeros((n2, n3, n4, S, 3))
        selfc = np.zeros((n2, n3, n4), bool)
        for i2 in range(n2):
            for i3 in range(n3):
                for i4 in range(n4):
                    q = np.array([0.0, self.axes[1][i2], self.axes[2][i3], self.axes[3][i4], 0.0])
                    planar[i2, i3, i4] = self.body.spheres(q)
                    if self.self_collision_fn is not None:
                        selfc[i2, i3, i4] = bool(self.self_collision_fn(q))
        T0 = np.eye(4) if yaw_pose is None else yaw_pose(0.0)
        T0i = np.linalg.inv(T0)
        local = planar.reshape(-1, 3) @ T0i[:3, :3].T + T0i[:3, 3]
        clear = np.zeros(self.shape)
        clear_soft = np.zeros(self.shape)
        r = np.tile(self.body.radii, n2 * n3 * n4)
        node_c = np.zeros((n1, n2 * n3 * n4, S, 3), np.float32)
        jaw0 = np.array([self.jaw_fn(np.array([0.0, self.axes[1][i2], self.axes[2][i3],
                                                self.axes[3][i4]]))
                         for i2 in range(n2) for i3 in range(n3) for i4 in range(n4)])
        jaw_local = jaw0 @ T0i[:3, :3].T + T0i[:3, 3]
        node_jaw = np.zeros((n1, n2 * n3 * n4, 3), np.float32)
        jaw_d = np.zeros((n1, n2 * n3 * n4))
        for i1 in range(n1):
            a = float(self.axes[0][i1])
            if yaw_pose is None:
                T = np.eye(4)
                T[:3, :3] = np.array([[math.cos(a), -math.sin(a), 0.0],
                                      [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            else:
                T = yaw_pose(a)
            c = local @ T[:3, :3].T + T[:3, 3]
            d = self.clearance_points(c, r).reshape(n2, n3, n4, S).min(axis=3)
            d[selfc] = -1.0
            clear[i1] = d
            clear_soft[i1] = self.soft_points(c, r).reshape(n2, n3, n4, S).min(axis=3)
            node_c[i1] = c.reshape(-1, S, 3)
            j = jaw_local @ T[:3, :3].T + T[:3, 3]
            node_jaw[i1] = j
            jaw_d[i1] = self.clearance_points(j, np.zeros(len(j)))
        self.clear = clear.reshape(-1)
        self.clear_soft = clear_soft.reshape(-1)
        self.node_c = node_c.reshape(self.n, S, 3)
        self.node_jaw = node_jaw.reshape(self.n, 3)
        self.jaw_d = jaw_d.reshape(-1)
        self._edges()
        free = self.clear >= self.hard_m
        self.stats = dict(nodes=self.n, free=int(free.sum()), edges=int(len(self.data)),
                          self_collision_planar=int(selfc.sum()), cloud_points=int(len(self.cloud)),
                          body_spheres=S)
        return self.stats

    def penalty(self, d):
        return np.minimum(np.square(np.clip((self.soft_m - d) / self.soft_m, 0.0, None)),
                          self.pen_max)

    def _edges(self):
        idx = np.arange(self.n).reshape(self.shape)
        steps = [float(a[1] - a[0]) if len(a) > 1 else 0.0 for a in self.axes]
        free = (self.clear >= self.hard_m).reshape(self.shape)
        pen = self.penalty(np.minimum(self.clear, self.clear_soft)).reshape(self.shape)
        rows, cols, w = [], [], []
        for off in np.ndindex(3, 3, 3, 3):
            o = np.array(off) - 1
            if not np.any(o):
                continue
            src = tuple(slice(max(0, -k), self.shape[i] - max(0, k)) for i, k in enumerate(o))
            dst = tuple(slice(max(0, k), self.shape[i] - max(0, -k)) for i, k in enumerate(o))
            ok = free[src] & free[dst]
            dq = np.abs(o) * np.array(steps)
            t = (dq.max() + self.eps * dq.sum()) / self.vmax
            cost = t * (1.0 + self.soft_w * 0.5 * (pen[src] + pen[dst]))
            rows.append(idx[src][ok])
            cols.append(idx[dst][ok])
            w.append(cost[ok])
        rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        # two extra, edgeless nodes: the query's start (n) and goal (n + 1)
        m = csr_matrix((w, (rows, cols)), shape=(self.n + 2, self.n + 2))
        self.data, self.indices, self.indptr = m.data, m.indices, m.indptr

    # ---------------------------------------------------------------- query
    def segment_cost(self, qa, qb, spheres=None, carry_r=0.0, step=0.03,
                     relax_a=None, relax_b=None):
        """(cost, min clearance) of the straight joint-space segment, sampled
        every `step` rad of its Chebyshev length; cost None when it is not free.

        relax_a / relax_b: the clearance the segment may have within
        relax_span rad (Chebyshev) of qa / qb, when that end is a leg's start
        or goal sitting closer to an obstacle than hard_m (see plan). Beyond
        the span, and at an end without a relaxation, hard_m applies.

        MEASURED pilot 1 (2026-11-10, seed 2, pick 1): with the relaxation
        applied to the WHOLE end segment the planner accepted a last segment
        0.83 rad long whose clearance to the bucket rim was -5 .. -12 mm from
        base_z -0.43 on (it only had to stay above the start pose's -22.6 mm),
        and the arm stopped on the rim at base_z -0.505, 0.629 rad short.
        """
        qa, qb = np.asarray(qa, float)[:4], np.asarray(qb, float)[:4]
        dq = np.abs(qb - qa)
        L = float(dq.max())
        n = max(1, int(math.ceil(L / step)))
        pen, dmin = 0.0, np.inf
        for k in range(n + 1):
            d, d_pen = self.clearance2(qa + (qb - qa) * (k / n), spheres, carry_r)
            dmin = min(dmin, d)
            thr = self.hard_m
            if relax_a is not None and L * k / n <= self.relax_span:
                thr = min(thr, relax_a)
            if relax_b is not None and L * (n - k) / n <= self.relax_span:
                thr = min(thr, relax_b)
            if d < thr:
                return None, dmin
            pen += float(self.penalty(d_pen))
        t = (L + self.eps * float(dq.sum())) / self.vmax
        return t * (1.0 + self.soft_w * pen / (n + 1)), dmin

    def _corners(self, q):
        """Lattice nodes at the corners of the cell containing q."""
        q = np.clip(np.asarray(q, float)[:4], self.lo, self.hi)
        lo_i = []
        for k in range(4):
            a = self.axes[k]
            i = int(np.clip(np.searchsorted(a, q[k]) - 1, 0, len(a) - 2)) if len(a) > 1 else 0
            lo_i.append(i)
        out = []
        for off in np.ndindex(2, 2, 2, 2):
            ii = [min(lo_i[k] + off[k], self.shape[k] - 1) for k in range(4)]
            out.append(int(np.ravel_multi_index(ii, self.shape)))
        return sorted(set(out))

    def _attach(self, q, spheres, carry_r, relaxed):
        """[(node, cost)] lattice nodes reachable from q by a straight segment.

        relaxed: the clearance the segment may have within relax_span of q. A
        leg starts where the last one ended (the grasp site, the bucket),
        which can be closer to an obstacle than a free node is allowed to be;
        leaving it must be legal, but only while leaving it.
        Corners of the enclosing cell first, then a wider ring."""
        q = np.asarray(q, float)[:4]
        free = self.clear >= self.hard_m
        cand = [n for n in self._corners(q) if free[n]]
        out = []
        for ring in (0, 1, 2):
            if ring:
                steps = np.array([float(a[1] - a[0]) for a in self.axes])
                allq = self.node_q(np.arange(self.n))
                near = np.flatnonzero(free & np.all(np.abs(allq - q) <= (ring + 1) * steps, axis=1))
                cand = [int(n) for n in near if n not in {c for c, _ in out}]
            for n in cand:
                cost, _ = self.segment_cost(q, self.node_q(n), spheres, carry_r, relax_a=relaxed)
                if cost is not None:
                    out.append((n, cost))
            if out:
                break
        return out

    def plan(self, q_start, q_goal, spheres=None, carry_r=0.0, max_lazy=200,
             shortcut=True, start_relax_m=0.03):
        """Least-cost free path from q_start to q_goal.

        Returns (waypoints [q_start, ..., q_goal] or None, info). info carries
        the cost (s at vmax, penalised), the smallest clearance on the path,
        the lattice path before shortcutting, and why it failed if it did.

        An end pose closer than hard_m to an obstacle (down to start_relax_m
        inside the model) is accepted, and the path may hold that end's own
        clearance within relax_span of it -- never less, never farther along.
        """
        q_start, q_goal = np.asarray(q_start, float)[:4], np.asarray(q_goal, float)[:4]
        info = dict(lazy_rounds=0, removed_edges=0)
        d0 = self.clearance(q_start, spheres, carry_r, detail=True)
        d1 = self.clearance(q_goal, spheres, carry_r, detail=True)
        info.update(start_clearance=d0, goal_clearance=d1)
        if min(d0[0], d1[0]) < self.hard_m - start_relax_m:
            info["why"] = ("start or goal deeper than start_relax_m %.3f inside an obstacle: "
                           "start %.4f m (%s), goal %.4f m (%s)"
                           % (start_relax_m, d0[0], d0[1], d1[0], d1[1]))
            return None, info
        rs = min(self.hard_m, d0[0]) - 1e-6
        rg = min(self.hard_m, d1[0]) - 1e-6
        direct, dmin = self.segment_cost(q_start, q_goal, spheres, carry_r, relax_a=rs, relax_b=rg)
        s_att = self._attach(q_start, spheres, carry_r, rs)
        g_att = self._attach(q_goal, spheres, carry_r, rg)
        if not s_att or not g_att:
            if direct is not None:
                info.update(cost=direct, min_clearance=dmin, lattice=[], via="direct")
                return [q_start, q_goal], info
            info["why"] = "no free lattice node reachable from the %s" % (
                "start" if not s_att else "goal")
            return None, info
        data = self.data.copy()
        blocked = self.blocked_nodes(spheres, carry_r)
        if blocked.any():
            data = np.where(blocked[self.indices], BLOCKED, data)
            s_att = [(n, c) for n, c in s_att if not blocked[n]] or s_att
            g_att = [(n, c) for n, c in g_att if not blocked[n]] or g_att
        info["blocked_nodes"] = int(blocked.sum())
        S, G = self.n, self.n + 1
        ends = csr_matrix(([c for _, c in s_att] + [c for _, c in g_att],
                           ([S] * len(s_att) + [n for n, _ in g_att],
                            [n for n, _ in s_att] + [G] * len(g_att))),
                          shape=(self.n + 2, self.n + 2))
        best, nodes = None, None
        # One graph per query; rejected edges are set to BLOCKED in place and
        # every edge's check is remembered, so a round costs one Dijkstra plus
        # the checks of edges never seen before.
        # MEASURED pilot 2 (2026-11-13, seed 2, pick 2 place): the replayed
        # query needed 22 rounds, each rejecting one edge where the wrist
        # passes ~1 cm inside the model between nodes; with max_lazy 30 and
        # the graph rebuilt every round the live run ran out of rounds.
        g = csr_matrix((data, self.indices, self.indptr), shape=(self.n + 2, self.n + 2)) + ends
        g.sort_indices()
        checked = {}

        def edge_ok(u, v):
            k = (min(u, v), max(u, v))
            if k not in checked:
                checked[k] = self.segment_cost(self.node_q(u), self.node_q(v),
                                               spheres, carry_r)[0] is not None
            return checked[k]

        for rnd in range(max_lazy + 1):
            info["lazy_rounds"] = rnd
            dist, pred = _sp_dijkstra(g, directed=True, indices=S, return_predecessors=True)
            if not np.isfinite(dist[G]) or dist[G] >= BLOCKED / 2:
                best = None
                break
            best = (float(dist[G]),)
            nodes = [int(pred[G])]
            while pred[nodes[-1]] != S:
                nodes.append(int(pred[nodes[-1]]))
            nodes.reverse()
            # every edge of the candidate, not only its first bad one: a path
            # near the bucket can have several, and each costs a search
            bad = [(u, v) for u, v in zip(nodes[:-1], nodes[1:]) if not edge_ok(u, v)]
            if not bad:
                break
            for u0, v0 in bad:
                for u, v in ((u0, v0), (v0, u0)):
                    hit = np.flatnonzero(g.indices[g.indptr[u]:g.indptr[u + 1]] == v)
                    g.data[g.indptr[u] + hit] = BLOCKED
            info["removed_edges"] += len(bad)
            best = None
        if best is None:
            if direct is not None:
                info.update(cost=direct, min_clearance=dmin, lattice=[], via="direct")
                return [q_start, q_goal], info
            info["why"] = "no free path on the map (%d lazy rounds, %d edges removed)" % (
                info["lazy_rounds"], info["removed_edges"])
            return None, info
        path = [q_start] + [self.node_q(n) for n in nodes] + [q_goal]
        info["lattice"] = [p.tolist() for p in path]
        info["lattice_cost"] = float(best[0])
        info["via"] = "dijkstra"
        if direct is not None and direct <= best[0]:
            path, info["via"] = [q_start, q_goal], "direct"
        elif shortcut:
            path = self.shortcut(path, spheres, carry_r, rs, rg)
        cost, dmin, last = 0.0, np.inf, len(path) - 2
        for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
            c, d = self.segment_cost(a, b, spheres, carry_r,
                                     relax_a=rs if k == 0 else None,
                                     relax_b=rg if k == last else None)
            if c is None:
                info["why"] = "segment %d of the final path is not free (clearance %.4f m)" % (k, d)
                return None, info
            cost, dmin = cost + c, min(dmin, d)
        info.update(cost=float(cost), min_clearance=float(dmin))
        return path, info

    def check_trajectory(self, traj, spheres=None, carry_r=0.0, every=2):
        """(ok, worst clearance, index) of a sampled trajectory against the
        same rule plan uses: hard_m everywhere, except within relax_span of
        its first / last point, where that end's own clearance is the floor."""
        traj = np.asarray(traj, float)
        if not len(traj):
            return True, np.inf, -1
        r0 = min(self.hard_m, self.clearance(traj[0], spheres, carry_r)) - 1e-6
        r1 = min(self.hard_m, self.clearance(traj[-1], spheres, carry_r)) - 1e-6
        worst, at = np.inf, -1
        for i in list(range(0, len(traj), every)) + [len(traj) - 1]:
            d = self.clearance(traj[i], spheres, carry_r)
            thr = self.hard_m
            if np.max(np.abs(traj[i, :4] - traj[0, :4])) <= self.relax_span:
                thr = min(thr, r0)
            if np.max(np.abs(traj[i, :4] - traj[-1, :4])) <= self.relax_span:
                thr = min(thr, r1)
            if d - thr < worst:
                worst, at = d - thr, i
        return worst >= -1e-4, float(worst), at

    def blocked_nodes(self, spheres=None, carry_r=0.0):
        """Free nodes that a query makes unusable: a body sphere meets one of
        the query's obstacle spheres, or the carried fruit (radius carry_r at
        the jaw) meets a static obstacle or a query sphere."""
        blocked = np.zeros(self.n, bool)
        r = self.body.radii.astype(np.float32)
        for c, rs in (spheres or []):
            c = np.asarray(c, np.float32)
            d = np.linalg.norm(self.node_c - c, axis=2) - r
            blocked |= d.min(axis=1) - rs < self.hard_m
            if carry_r > 0.0:
                blocked |= np.linalg.norm(self.node_jaw - c, axis=1) - carry_r - rs < self.hard_m
        if carry_r > 0.0:
            blocked |= self.jaw_d - carry_r < self.hard_m
        return blocked

    def shortcut(self, path, spheres=None, carry_r=0.0, relax_start=None, relax_goal=None):
        """Greedy: from each waypoint jump to the farthest later one whose
        straight segment is free and costs no more than the part it replaces.
        The end relaxations apply only at the path's own ends (segment_cost)."""
        last = len(path) - 1

        def cost(i, j):
            return self.segment_cost(path[i], path[j], spheres, carry_r,
                                     relax_a=relax_start if i == 0 else None,
                                     relax_b=relax_goal if j == last else None)[0]
        seg = [cost(i, i + 1) for i in range(last)]
        if any(c is None for c in seg):
            return path                     # nothing to improve on safely
        out, i = [path[0]], 0
        while i < last:
            j_best = i + 1
            for j in range(last, i + 1, -1):
                c = cost(i, j)
                if c is not None and c <= sum(seg[i:j]) + 1e-9:
                    j_best = j
                    break
            out.append(path[j_best])
            i = j_best
        return out


# ---------------------------------------------------------------- retiming
def retime(waypoints, vmax, rate_hz, blend_s=0.4):
    """One trajectory through the waypoints without stopping at them.

    The polyline is flown at the Chebyshev speed vmax (each segment lasts
    max_i |dq_i| / vmax, so no joint exceeds vmax), held blend_s / 2 at both
    ends, and averaged over a sliding window of blend_s. The average of a
    piecewise-linear path is piecewise parabolic: it starts and ends at rest
    exactly on the end points, no joint exceeds vmax, the acceleration is at
    most (change of joint velocity at a corner) / blend_s, and a corner is cut
    by at most |dv| * blend_s / 8. Returns (traj (N,4), seconds).

    K.plan stops at every waypoint (quintic, 1.875 x the constant-speed time
    per segment); this takes sum(T_i) + blend_s.
    """
    w = [np.asarray(p, float)[:4] for p in waypoints]
    dt = 1.0 / float(rate_hz)
    if len(w) < 2:
        return np.array(w), 0.0
    T = [float(np.max(np.abs(b - a))) / vmax for a, b in zip(w[:-1], w[1:])]
    keep = [0] + [i + 1 for i, t in enumerate(T) if t > 1e-9]
    w = [w[i] for i in keep]
    T = [t for t in T if t > 1e-9]
    if not T:
        return np.array([w[0]]), 0.0
    sub = max(1, int(round(dt / 0.005)))               # fine grid: 5 ms or finer
    h = dt / sub
    knots = np.r_[0.0, np.cumsum(T)]
    total = float(knots[-1])
    t = np.arange(0.0, total + blend_s + h / 2, h) - blend_s / 2.0
    tc = np.clip(t, 0.0, total)
    lin = np.stack([np.interp(tc, knots, [p[k] for p in w]) for k in range(4)], axis=1)
    m = max(1, int(round(blend_s / h)))
    pad = np.vstack([np.repeat(lin[:1], m // 2, axis=0), lin,
                     np.repeat(lin[-1:], m - m // 2, axis=0)])
    cs = np.vstack([np.zeros((1, 4)), np.cumsum(pad, axis=0)])
    smooth = (cs[m:] - cs[:-m]) / m
    smooth = smooth[:len(lin) + 1]
    traj = smooth[sub::sub]
    if np.max(np.abs(traj[-1] - w[-1])) > 1e-9:
        traj = np.vstack([traj, w[-1]])
    return traj, len(traj) * dt


def path_time(waypoints, vmax):
    """Constant-speed (Chebyshev) time of a polyline, s."""
    w = [np.asarray(p, float)[:4] for p in waypoints]
    return float(sum(np.max(np.abs(b - a)) for a, b in zip(w[:-1], w[1:])) / vmax)


def quintic_time(waypoints, vmax):
    """What K.plan takes for the same waypoints (it stops at each), s."""
    return 1.875 * path_time(waypoints, vmax)


# -------------------------------------------------- building from the scene
def load_collision_scene(path, mesh_root=None):
    """The scene SDF's COLLISION shapes in world coordinates:
    {"tri": (T,3,3), "cyl": (C,7) as (p0, p1, radius), "sph": (S,4)}.

    search_motion.load_scene returns visuals and collisions together (it
    serves a visibility planner); the map needs to know which surfaces stop
    the arm. Same link-pose resolver and shape handling as that loader.
    """
    import xml.etree.ElementTree as ET
    from ua_ibvs_sim import anchor_attachment as AA
    from ua_ibvs_sim import canopy_visibility as CV
    root = ET.parse(path).getroot()
    base = os.path.dirname(os.path.abspath(path))
    mesh_root = mesh_root or os.path.dirname(base)
    W, _, _, model_root = AA.load_model(path)
    tri, cyl, sph = [np.zeros((0, 3, 3))], [np.zeros((0, 7))], [np.zeros((0, 4))]
    for link in root.iter("link"):
        try:
            p_link, R_link = W(link.get("name"))
        except Exception:                                 # noqa: BLE001
            continue
        for shape in link.findall("collision"):
            g = shape.find("geometry")
            if g is None:
                continue
            v = np.fromstring(shape.findtext("pose", "0 0 0 0 0 0"), sep=" ")
            p = np.asarray(p_link) + np.asarray(model_root) + np.asarray(R_link) @ v[:3]
            R = np.asarray(R_link) @ CV._rpy(*v[3:])
            mesh, box, cylinder, sphere = (g.find(k) for k in ("mesh", "box", "cylinder", "sphere"))
            if mesh is not None:
                rel = mesh.findtext("uri", "").split("://", 1)[-1]
                cands = [os.path.join(mesh_root, rel), os.path.join(base, rel.split("/", 1)[-1])]
                asset = next((n for n in cands if os.path.isfile(n)), None)
                if asset is not None:
                    t = CV._mesh_triangles(asset)
                    scale = np.fromstring(mesh.findtext("scale", "1 1 1"), sep=" ")
                    if len(t):
                        tri.append(np.einsum("ij,tvj->tvi", R, t * scale) + p)
            elif box is not None:
                ext = np.fromstring(box.findtext("size"), sep=" ") / 2
                verts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * ext
                faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                         (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
                t = [verts[list(i)] for a, b, c, d in faces for i in ((a, b, c), (a, c, d))]
                tri.append(np.einsum("ij,tvj->tvi", R, t) + p)
            elif cylinder is not None:
                axis = R @ np.array([0.0, 0.0, float(cylinder.findtext("length")) / 2])
                cyl.append(np.array([np.r_[p - axis, p + axis, float(cylinder.findtext("radius"))]]))
            elif sphere is not None:
                sph.append(np.array([np.r_[p, float(sphere.findtext("radius"))]]))
    return {"tri": np.concatenate(tri), "cyl": np.concatenate(cyl), "sph": np.concatenate(sph)}


def _scene_cloud(occ, base, spacing, radius_m):
    """Surface samples of a scene dict (tri, cyl) in base_link, one per voxel."""
    tri = np.asarray(occ["tri"], float).reshape(-1, 3, 3) - base
    near = (np.linalg.norm(tri.mean(axis=1), axis=1) <= radius_m + 1.0) if len(tri) else np.zeros(0, bool)
    cyl = np.asarray(occ["cyl"], float).reshape(-1, 7).copy()
    cyl[:, 0:3] -= base
    cyl[:, 3:6] -= base
    cloud = np.vstack([sample_triangles(tri[near], spacing), sample_cylinders(cyl, spacing)])
    cloud = cloud[np.linalg.norm(cloud, axis=1) <= radius_m + 0.05]
    # One point per voxel of spacing / 2. The plant mesh's triangles are
    # 4-10 mm, so the raw samples repeat every vertex about six times, and
    # nearest-neighbour queries on the repeated cloud took ~0.4 ms each
    # (MEASURED 2026-11-10: 436 340 points, 5000 bounded queries 2.18 s; one
    # per 4 mm voxel, 17 337 points, 0.05 s). The surface moves by at most
    # spacing / 4 * sqrt(3).
    vox = 0.5 * spacing
    if len(cloud):
        cloud = np.unique(np.round(cloud / vox).astype(np.int32), axis=0) * vox
    return cloud


def from_guard(guard, base_xyz, limits, jaw_fn, cache_dir=None, spacing=0.008,
               pedestal=None, scene_sdf=None, mesh_root=None, **kw):
    """Build (or load from cache_dir) the map for a CollisionGuard's robot
    (guard.shapes, guard.transforms) and scene. base_xyz: base_link in the
    scene's world frame. scene_sdf given: its collision geometry is the hard
    cloud and guard.occ (visuals and collisions) the soft one; without it
    every surface of guard.occ is hard."""
    base = np.asarray(base_xyz, float)
    radius = kw.get("cloud_radius_m", 0.80)
    body = Body(guard.shapes, guard.groups, guard.adjacent, guard.transforms,
                guard.names)
    all_cloud = _scene_cloud(guard.occ, base, spacing, radius)
    if scene_sdf:
        cloud = _scene_cloud(load_collision_scene(scene_sdf, mesh_root), base, spacing, radius)
        soft_cloud = all_cloud
    else:
        cloud, soft_cloud = all_cloud, None
    key = hashlib.sha1(repr((
        [(n, np.round(T, 5).tolist(), np.round(e, 5).tolist(), c, s) for n, T, e, c, s in guard.shapes],
        np.round(base, 4).tolist(), len(cloud), float(np.round(cloud.sum(), 3)),
        0 if soft_cloud is None else (len(soft_cloud), float(np.round(soft_cloud.sum(), 3))),
        np.round(np.asarray(limits, float)[:4], 5).tolist(), spacing, pedestal,
        sorted((k, repr(v)) for k, v in kw.items()), "v5")).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, "transit_map_%s.npz" % key) if cache_dir else None
    tm = TransitMap(body, limits, jaw_fn, None, cloud=cloud, soft_cloud=soft_cloud,
                    pedestal=pedestal, **kw)
    if path and os.path.isfile(path):
        z = np.load(path)
        tm.clear, tm.clear_soft = z["clear"], z["clear_soft"]
        tm.node_c, tm.node_jaw, tm.jaw_d = z["node_c"], z["node_jaw"], z["jaw_d"]
        tm._edges()
        tm.stats = dict(nodes=tm.n, free=int((tm.clear >= tm.hard_m).sum()),
                        edges=int(len(tm.data)), cloud_points=int(len(tm.cloud)),
                        soft_points=int(len(tm.soft_cloud)),
                        body_spheres=int(len(body.radii)), cache=path)
        return tm
    tm.build()
    tm.stats["soft_points"] = int(len(tm.soft_cloud))
    if path:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(path, clear=tm.clear, clear_soft=tm.clear_soft, node_c=tm.node_c,
                     node_jaw=tm.node_jaw, jaw_d=tm.jaw_d)
            tm.stats["cache"] = path
        except OSError:
            pass
    return tm
