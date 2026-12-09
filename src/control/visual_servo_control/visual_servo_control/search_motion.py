"""Deterministic search planning and conservative swept-geometry checks.

Uses the live URDF collision primitives/limits and the existing scene geometry.
It deliberately refuses unsupported collision meshes rather than treating them
as empty space. Self collision uses an OBB broad phase and convex support-map
narrow phase; bounding spheres conservatively check clearance from the plant.
This is a static scene checker, not a dynamic MoveIt planning scene.
"""
import math
import os
from itertools import combinations
import xml.etree.ElementTree as ET

import numpy as np

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import vs_common as V
from ua_ibvs_sim import approach_pose as AP
from ua_ibvs_sim import camera_fk as FK
from ua_ibvs_sim import canopy_visibility as CV
from ua_ibvs_sim import anchor_attachment as AA


def origin(element):
    T = np.eye(4)
    if element is not None:
        T[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        T[:3, :3] = FK._rpy_matrix(*np.fromstring(element.get("rpy", "0 0 0"), sep=" "))
    return T


def primitive_support(T, ext, cylinder, sphere, direction):
    """Support point of a URDF box, finite cylinder, or sphere."""
    d = T[:3, :3].T @ direction
    if sphere:
        point = ext[0]*d/max(np.linalg.norm(d), 1e-15)
    elif cylinder:
        point = np.r_[ext[0]*d[:2]/max(np.linalg.norm(d[:2]), 1e-15),
                      ext[2]*(1 if d[2] >= 0 else -1)]
    else:
        point = np.where(d >= 0, ext, -ext)
    return T[:3, 3]+T[:3, :3]@point


def primitives_intersect(a, b):
    """GJK narrow phase; nonconvergence conservatively counts as collision.

The closest point of the <=4-vertex simplex is computed over its faces with
nonnegative barycentric coordinates. This avoids a cylinder's enclosing box
creating false self-collisions at the folded shoulder of this particular arm.
"""
    def support(d):
        return primitive_support(*a, d)-primitive_support(*b, -d)

    closest = a[0][:3, 3]-b[0][:3, 3]
    if np.linalg.norm(closest) < 1e-12:
        return True
    simplex = []
    for _ in range(64):
        d = -closest
        w = support(d)
        if np.dot(w, d) < -1e-12:
            return False  # separating plane, an actual certificate
        simplex.append(w)
        best = None
        for size in range(1, min(len(simplex), 4)+1):
            for indices in combinations(range(len(simplex)), size):
                P = np.array([simplex[i] for i in indices]).T
                if size == 1:
                    weights = np.ones(1)
                else:
                    matrix = np.block([[P.T@P, np.ones((size, 1))],
                                       [np.ones((1, size)), np.zeros((1, 1))]])
                    weights = np.linalg.lstsq(matrix, np.r_[np.zeros(size), 1.], rcond=None)[0][:size]
                if np.min(weights) < -1e-10:
                    continue
                point = P@weights
                norm = float(np.dot(point, point))
                if best is None or norm < best[0]:
                    best = norm, point, [simplex[i] for i, weight in zip(indices, weights) if weight > 1e-10]
        if best is None:
            return True
        norm, closest, simplex = best
        if norm < 1e-16:
            return True
    return True


def load_scene(path, mesh_root):
    """Use the existing canopy loader and include its omitted boxes/colliders.

That loader intentionally skips missing/unsupported visual assets for visibility
plots. A motion safety caller must instead refuse an incomplete scene.
"""
    occ = CV.load_occluders(path, mesh_root or None)
    root = ET.parse(path).getroot()
    base = os.path.dirname(os.path.abspath(path))
    mesh_root = mesh_root or os.path.dirname(base)
    W, _, _, model_root = AA.load_model(path)
    tri, cyl, sph = [occ["tri"]], [occ["cyl"]], [occ["sph"]]
    for link in root.iter("link"):
        p_link, R_link = W(link.get("name"))
        for shape in list(link.findall("visual")) + list(link.findall("collision")):
            g = shape.find("geometry")
            if g is None:
                raise ValueError("scene shape missing geometry")
            pe = shape.findtext("pose", "0 0 0 0 0 0")
            v = np.fromstring(pe, sep=" ")
            p = np.asarray(p_link)+np.asarray(model_root)+np.asarray(R_link)@v[:3]
            R = np.asarray(R_link)@CV._rpy(*v[3:])
            mesh, box, cylinder, sphere = (g.find(k) for k in ("mesh", "box", "cylinder", "sphere"))
            if mesh is not None:
                uri = mesh.findtext("uri", "")
                rel = uri.split("://", 1)[-1]
                candidates = [os.path.join(mesh_root, rel), os.path.join(base, rel.split("/", 1)[-1])]
                asset = next((name for name in candidates if os.path.isfile(name)), None)
                if asset is None or not len(CV._mesh_triangles(asset)):
                    raise ValueError("missing/unsupported scene mesh " + uri)
                if shape.tag == "collision":
                    t = CV._mesh_triangles(asset)
                    scale = np.fromstring(mesh.findtext("scale", "1 1 1"), sep=" ")
                    tri.append(np.einsum("ij,tvj->tvi", R, t*scale)+p)
            elif box is not None:
                ext = np.fromstring(box.findtext("size"), sep=" ")/2
                verts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*ext
                faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                         (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
                triangles = [verts[list(indices)] for a, b, c, d in faces
                             for indices in ((a, b, c), (a, c, d))]
                tri.append(np.einsum("ij,tvj->tvi", R, triangles)+p)
            elif cylinder is not None:
                if shape.tag == "collision":
                    axis = R@np.array([0., 0., float(cylinder.findtext("length"))/2])
                    cyl.append(np.array([np.r_[p-axis, p+axis, float(cylinder.findtext("radius"))]]))
            elif sphere is not None:
                if shape.tag == "collision":
                    sph.append(np.array([np.r_[p, float(sphere.findtext("radius"))]]))
            else:
                raise ValueError("unsupported scene geometry on " + link.get("name"))
    return {"tri": np.concatenate(tri), "cyl": np.concatenate(cyl), "sph": np.concatenate(sph)}


class CollisionGuard:
    def __init__(self, urdf, scene_sdf, mesh_root, base, names, grip, config):
        if not scene_sdf:
            raise ValueError("search_scene_sdf is required; plant geometry unavailable")
        self.c, self.base, self.names, self.grip = config, np.asarray(base), names, grip
        self.occ = load_scene(scene_sdf, mesh_root)
        if not any(len(v) for v in self.occ.values()):
            raise ValueError("empty scene geometry; search refused")
        self.tri_index = AP.triangle_index(self.occ["tri"])
        self.joints, self.shapes, self.groups = {}, [], {"base_link": "base_link"}
        root = ET.fromstring(urdf)
        self.bounds, self.velocity = [], []
        by_name = {j.get("name"): j for j in root.findall("joint")}
        for name in names:
            lim = by_name[name].find("limit")
            self.bounds.append([float(lim.get("lower")), float(lim.get("upper"))])
            self.velocity.append(float(lim.get("velocity")))
        self.bounds, self.velocity = np.array(self.bounds), np.array(self.velocity)
        for j in root.findall("joint"):
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            axis = j.find("axis")
            self.joints[child] = (parent, j.get("name"), j.get("type"),
                                  origin(j.find("origin")),
                                  np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.array([1., 0., 0.]))
        pending = dict(self.joints)
        self.adjacent = set()
        while pending:
            progress = False
            for child, (parent, name, kind, T, axis) in list(pending.items()):
                if parent not in self.groups:
                    continue
                self.groups[child] = self.groups[parent] if kind == "fixed" else child
                if kind != "fixed":
                    self.adjacent.add(frozenset((self.groups[parent], child)))
                del pending[child]
                progress = True
            if not progress:
                break  # base_mount/world are ancestors, not moving arm links
        for link in root.findall("link"):
            name = link.get("name")
            if name not in self.groups:
                continue
            for shape in link.findall("collision"):
                g = shape.find("geometry")
                box, cyl, sphere = g.find("box"), g.find("cylinder"), g.find("sphere")
                if box is not None:
                    ext = np.fromstring(box.get("size"), sep=" ") / 2
                elif cyl is not None:
                    ext = np.array([float(cyl.get("radius"))]*2 + [float(cyl.get("length"))/2])
                elif sphere is not None:
                    ext = np.full(3, float(sphere.get("radius")))
                else:
                    raise ValueError("unsupported collision geometry on " + name)
                self.shapes.append((name, origin(shape.find("origin")), ext,
                                    cyl is not None, sphere is not None))
        if not self.shapes:
            raise ValueError("no robot collision geometry")

    def transforms(self, q):
        values = dict(zip(self.names, q))
        values.update(gripper=self.grip, gripper_mimic=self.grip)
        poses = {"base_link": np.eye(4)}

        def pose(child):
            if child not in poses:
                parent, name, kind, T, axis = self.joints[child]
                motion = np.eye(4)
                if kind in ("revolute", "continuous"):
                    motion[:3, :3] = FK._axis_angle(axis, values.get(name, 0.0))
                elif kind == "prismatic":
                    motion[:3, 3] = axis * values.get(name, 0.0)
                elif kind != "fixed":
                    raise ValueError("unsupported joint " + kind)
                poses[child] = pose(parent) @ T @ motion
            return poses[child]
        for name, *_ in self.shapes:
            pose(name)
        return poses

    def point_distance(self, p):
        tri, cyl, sph = (self.occ[k] for k in ("tri", "cyl", "sph"))
        d = AP._min_triangle_distance(p, tri, self.tri_index)
        if len(sph):
            d = min(d, float(np.min(np.linalg.norm(sph[:, :3]-p, axis=1)-sph[:, 3])))
        if len(cyl):
            a, b, r = cyl[:, :3], cyl[:, 3:6], cyl[:, 6]
            ab = b-a
            t = np.clip(np.einsum("ij,ij->i", p-a, ab) /
                        np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
            d = min(d, float(np.min(np.linalg.norm(a+t[:, None]*ab-p, axis=1)-r)))
        return d

    def __call__(self, q):
        if V.cam_bar_hits_mount(q):
            return False, "collision: camera/pedestal"
        fruit = self.occ["sph"]
        if len(fruit):
            distance = np.min(np.linalg.norm(fruit[:, :3] - (self.base+V.camera_pose(q)[1]), axis=1))
            if distance < self.c.min_camera_target_distance_m:
                return False, "minimum camera/fruit distance %.3f < %.3f m" % (distance, self.c.min_camera_target_distance_m)
        poses = self.transforms(q)
        boxes = [(name, poses[name] @ T, ext, cyl, sphere)
                 for name, T, ext, cyl, sphere in self.shapes]
        for i, (name, T, ext, cyl, sphere) in enumerate(boxes):
            for other, U, e2, cylinder2, sphere2 in boxes[:i]:
                groups = frozenset((self.groups[name], self.groups[other]))
                if len(groups) == 1 or groups in self.adjacent:
                    continue  # rigid assemblies and directly jointed links touch by design
                R = U[:3, :3].T
                if V._obb_hits_aabb(R @ (T[:3, 3]-U[:3, 3]), R @ T[:3, :3],
                                    ext, np.zeros(3), e2):
                    if primitives_intersect((T, ext, cyl, sphere),
                                            (U, e2, cylinder2, sphere2)):
                        return False, "self-collision: %s/%s" % (name, other)
            # Every collision body is checked against plant geometry, not just
            # the jaw origin. Capsule covering avoids a huge arm-link sphere.
            if cyl:
                n = max(1, int(math.ceil(2*ext[2] / max(ext[0], 1e-6))))
                dz = 2*ext[2]/n
                samples = [(np.array([0., 0., -ext[2]+(k+.5)*dz]),
                            math.hypot(ext[0], dz/2)) for k in range(n)]
            else:
                samples = [(np.zeros(3), float(ext[0] if sphere else np.linalg.norm(ext)))]
            margin = self.c.search_collision_margin_m
            if name in AP.GRIPPER_FRAMES:
                margin += self.c.min_gripper_plant_distance_m
            for offset, radius in samples:
                d = self.point_distance(self.base + T[:3, 3] + T[:3, :3] @ offset)-radius
                if d < margin:
                    return False, "plant collision/clearance %s: %.4f < %.4f m" % (name, d, margin)
        return True, "ok"


class SearchPlanner:
    def __init__(self, config, gripper_len, rate, guard):
        self.c, self.length, self.rate, self.guard = config, gripper_len, rate, guard

    def pose(self, reference_q, offset):
        # The arm supports XYZ + pitch, not arbitrary independent camera yaw.
        xyz = K.jaw_position(reference_q, self.length) + np.asarray(offset[:3])
        q, info = K.ik(xyz, V.tool_pitch(reference_q)+offset[3], self.length)
        if q is None:
            return None, "IK infeasible: " + info["reason"]
        return np.r_[q, reference_q[4:]], "ok"

    def check_point(self, q, reference, target_points=()):
        c = self.c
        jaw, cam = K.jaw_position(q, self.length), V.camera_pose(q)[1]
        jaw0, cam0 = K.jaw_position(reference, self.length), V.camera_pose(reference)[1]
        bounds = np.column_stack((np.maximum(self.guard.bounds[:, 0], V.LIMITS[:len(q), 0]),
                                  np.minimum(self.guard.bounds[:, 1], V.LIMITS[:len(q), 1])))
        if not np.all(np.isfinite(q)) or np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]):
            return False, "joint limit"
        if np.any(jaw < c.search_workspace_min_m) or np.any(jaw > c.search_workspace_max_m):
            return False, "workspace limit"
        if max(np.linalg.norm(jaw-jaw0), np.linalg.norm(cam-cam0)) > c.max_search_cartesian_step_m:
            return False, "swept Cartesian step exceeds maximum"
        cond = np.linalg.cond(K.jacob_jaw(q, self.length))
        if not np.isfinite(cond) or cond > c.search_max_condition:
            return False, "singularity: condition %.1f > %.1f" % (cond, c.search_max_condition)
        if any(np.linalg.norm(cam-np.asarray(p)) < c.min_camera_target_distance_m for p in target_points):
            return False, "minimum camera/fruit distance"
        return self.guard(q)

    def plan(self, current, goal, target_points=()):
        c = self.c
        current, goal = np.asarray(current), np.asarray(goal)
        jaw0, cam0 = K.jaw_position(current, self.length), V.camera_pose(current)[1]
        for p, base in ((K.jaw_position(goal, self.length), jaw0), (V.camera_pose(goal)[1], cam0)):
            if np.linalg.norm(p-base) > c.max_search_cartesian_step_m:
                return None, "maximum Cartesian search step exceeded"
        vmax = min(c.search_joint_velocity_rad_s, float(np.min(self.guard.velocity))) * c.search_motion_velocity_scale
        amax = c.search_joint_acceleration_rad_s2 * c.search_motion_acceleration_scale
        # Retiming the existing quintic limits joint velocity, acceleration,
        # and BOTH jaw and camera Cartesian speed, including rotation effects.
        delta = float(np.max(np.abs(goal-current)))
        duration = max(1/self.rate, 1.875*delta/vmax, math.sqrt(6*delta/amax))
        for _ in range(4):
            n = max(1, int(math.ceil(duration*self.rate)),
                    int(math.ceil(1.875*delta/c.search_collision_resolution_rad)))
            dt = max(1/self.rate, duration/n)
            u = np.linspace(0., 1., n+1)
            s = 10*u**3 - 15*u**4 + 6*u**5
            traj = current + s[:, None]*(goal-current)
            jaws = np.array([K.jaw_position(q, self.length) for q in traj])
            cams = np.array([V.camera_pose(q)[1] for q in traj])
            speed = max(float(np.linalg.norm(np.diff(p, axis=0), axis=1).max(initial=0)/dt)
                        for p in (jaws, cams))
            if speed <= c.search_cartesian_velocity_mps:
                break
            duration *= speed/c.search_cartesian_velocity_mps * 1.01
        if len(traj)*dt > c.search_motion_timeout_s:
            return None, "trajectory exceeds search motion timeout"
        for q in traj:
            ok, why = self.check_point(q, current, target_points)
            if not ok:
                return None, why
        return (traj, dt, vmax, amax), "ok"
