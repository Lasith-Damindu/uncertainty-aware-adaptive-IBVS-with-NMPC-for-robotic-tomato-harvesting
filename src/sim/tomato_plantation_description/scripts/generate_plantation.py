#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_plantation.py
======================
Procedural URDF generator for a greenhouse tomato plantation with
physically-parameterised deformable fruit.

WHY A GENERATOR INSTEAD OF A HAND-WRITTEN URDF
-----------------------------------------------
A single deformable fruit at LOD3 is 26 shell nodes x 3 prismatic DOF = 78
joints and 79 links. A 40-plant row with 10 trusses of 6 fruits is 2400
fruits. Hand-authoring that is not feasible, and xacro's recursion is both
slow and unreadable at this size. The generator also lets stiffness be
DERIVED from tissue moduli rather than guessed.

THE PHYSICS
-----------
URDF/SDF describe rigid multibody systems. There is no continuum element.
A tomato is modelled as a lumped mass-spring shell: a rigid core plus N
surface nodes, each connected to the core by three orthogonal prismatic
joints (one radial, two tangential) carrying linear spring-dampers.

Radial stiffness, from treating each node as a column of tissue of
cross-section A_i = 4*pi*R^2/N and length R:

    k_r = E * A_i / R = 4 * pi * E * R / N

Tangential stiffness, from the shear modulus G = E / (2(1+nu)):

    k_t = k_r / (2 * (1 + nu))

Damping from the measured loss tangent, zeta ~= tan_delta / 2:

    c = 2 * zeta * sqrt(k * m_node)

Rigid-fruit contact stiffness (LOD0/LOD1) is the Hertz sphere-on-plane law
linearised about a reference indentation d0:

    F      = (4/3) * E* * sqrt(R) * d^1.5,   E* = E / (1 - nu^2)
    kp     = dF/dd |_d0 = 2 * E* * sqrt(R * d0)
    kd     = 2 * zeta * sqrt(kp * m)

Stem bending uses Euler-Bernoulli beam theory, each internode reduced to a
pair of orthogonal torsional springs:

    I     = pi * d^4 / 64
    k_th  = E * I / L

LEVELS OF DETAIL
----------------
  lod0  rigid fruit, default contact           1 link,   0 joints
  lod1  rigid fruit, Hertz-calibrated contact  1 link,   0 joints
  lod2  6-node octahedral shell               19 links, 18 joints
  lod3  26-node shell                          79 links, 78 joints
  lod4  Fibonacci sphere, --shell-nodes N     3N+1 links, 3N joints

Typical use: whole plantation at lod1, and the handful of fruits the arm
will actually touch promoted to lod2/lod3 via --deformable-count.

USAGE
-----
  ./generate_plantation.py --cultivar round --rows 2 --plants-per-row 6 \
      --lod 1 --deformable-count 4 --deformable-lod 3 \
      --out ../urdf/generated/plantation.urdf

  ./generate_plantation.py --cultivar all --rows 1 --plants-per-row 10 \
      --out ../urdf/generated/plantation_all_cultivars.urdf

  ./generate_plantation.py --single-fruit --cultivar beefsteak \
      --stage red --lod 3 --out ../urdf/generated/fruit_beefsteak.urdf
"""

import argparse
import json
import math
import os
import random
import sys

try:
    import yaml
except ImportError:
    sys.exit("PyYAML required:  pip install pyyaml")

# Floor on any link's mass. Raised from 1e-5 in Phase 4.
#
# WHY A FLOOR AT ALL. A LOD3 shell splits 65% of the fruit's mass across 26
# nodes and then across three links per node, so a 9 g grape ends up with
# 7.5e-5 kg segments. The solver has to invert a mass matrix spanning that
# against the bodies they touch, and the conditioning of that inversion is set
# by the ratio, not by the absolute values. 1e-4 kg is 0.1 g -- still far
# lighter than anything it is coupled to, so the dynamics it participates in
# are unchanged, while the worst-case ratio improves by an order of magnitude.
#
# It is a NUMERICAL floor, not a physical mass. Where it binds, the fruit's
# total mass is no longer exactly cul.mass_g; check_physics.py reports the
# scenes where that happens.
MIN_MASS = 1.0e-4
MIN_INERTIA = 1.0e-9
DEG = math.pi / 180.0

# Travel limit of the abscission ("knuckle") joint, radians. Named because
# check_physics.py's ABSCISSION REACHABILITY table compares the detach angle
# against it: the two must not drift apart.
ABSCISSION_JOINT_LIMIT_RAD = 1.2

# Travel limit of the two leaf-petiole joints, radians. Same reason: the LEAF
# DROOP check scores the static deflection against it.
LEAF_JOINT_LIMIT_RAD = 1.4

# The droop angle of the petiole origin is sampled from this range. NEGATIVE
# pitch rotates the leaf's +x axis toward +z, i.e. the petiole leaves the stem
# tilted slightly UP, and gravity then pulls it down from there. The angle a
# leaf finally sits at below horizontal is (theta + droop), not theta.
LEAF_DROOP_RANGE_RAD = (-0.30, -0.10)


def leaf_petiole_stiffness(lf):
    """Torsional stiffness of one leaf petiole, Nm/rad.

    Euler-Bernoulli on the solid cylinder, times leaf.turgor_multiplier. One
    function so the generator and check_physics.py cannot disagree about what
    the leaf is.
    """
    dp = lf["petiole_diameter_mm"] * 1e-3
    Lp = lf["petiole_length_mm"] * 1e-3
    E = lf["E_MPa"] * 1e6
    return E * math.pi * dp ** 4 / 64.0 / Lp * lf.get("turgor_multiplier", 1.0)


def leaf_static_droop(lf, droop_rad, linear=False):
    """(theta, alpha): joint deflection and final angle below horizontal.

    Solves the real balance, in which the moment ARM shortens as the leaf
    droops:

        k * theta = m * g * L_com * cos(theta + droop)

    NOT theta = M/k. The difference is not cosmetic. At turgor 1.0 the linear
    form predicts 2.02 rad -- past the 1.4 rad joint limit, i.e. "the leaf
    rests on its hard stop", which is what this package's notes recorded.
    Solving the real balance gives 1.16 rad: inside the limit, held by the
    spring. Pass linear=True to reproduce the old figure.
    """
    m = 0.9 * lf["mass_g"] * 1e-3          # the leaf link carries 0.9 of it
    Lp = lf["petiole_length_mm"] * 1e-3
    Ll = lf["compound_length_mm"] * 1e-3
    l_com = Lp + Ll * 0.45
    k = leaf_petiole_stiffness(lf)
    m0 = m * 9.80665 * l_com
    if linear:
        th = m0 / k
        return th, th + droop_rad
    lo, hi = 0.0, 3.0
    for _ in range(200):                    # bisection; monotone in theta
        mid = 0.5 * (lo + hi)
        arm = math.cos(min(0.5 * math.pi, mid + droop_rad))
        if k * mid < m0 * arm:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    return th, th + droop_rad


# ---------------------------------------------------------------------------
# small vector helpers (kept dependency-free on purpose -- this must run on a
# bare Jetson with only the ROS python stack available)
# ---------------------------------------------------------------------------
def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vnorm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def vunit(a):
    n = vnorm(a)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def orthonormal_basis(n):
    """Return two unit vectors spanning the plane perpendicular to n."""
    n = vunit(n)
    ref = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    t1 = vunit(vcross(n, ref))
    t2 = vunit(vcross(n, t1))
    return t1, t2


def fmt(v):
    return "{:.8g}".format(v)


def xyz(v):
    return "{} {} {}".format(fmt(v[0]), fmt(v[1]), fmt(v[2]))


# ---------------------------------------------------------------------------
# inertia primitives
# ---------------------------------------------------------------------------
def rpy_to_matrix(r, p, y):
    """R = Rz(yaw) * Ry(pitch) * Rx(roll), the URDF convention."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp,     cp * sr,                cp * cr))


def mat_vec(R, v):
    return tuple(sum(R[i][k] * v[k] for k in range(3)) for i in range(3))


def mat_mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


IDENTITY_R = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def link_world_poses(u):
    """(position, R) of every link in the root frame, at zero configuration."""
    kids = {}
    has_parent = set()
    for jn, j in u.joint_info.items():
        kids.setdefault(j["parent"], []).append(jn)
        has_parent.add(j["child"])
    roots = [n for n in u.links if n not in has_parent]
    poses = {}
    for r in roots:
        poses[r] = ((0.0, 0.0, 0.0), IDENTITY_R)
        stack = [r]
        while stack:
            cur = stack.pop()
            p_cur, R_cur = poses[cur]
            for jn in kids.get(cur, []):
                j = u.joint_info[jn]
                R_j = rpy_to_matrix(*j["rpy"])
                off = mat_vec(R_cur, j["xyz"])
                poses[j["child"]] = (tuple(p_cur[i] + off[i] for i in range(3)),
                                     mat_mul(R_cur, R_j))
                stack.append(j["child"])
    return poses


def _axis_inertia(u, poses, link, axis_w, origin_w):
    """One link's inertia about a world-frame axis line, parallel-axis shifted."""
    m, (ixx, iyy, izz), com = u.link_info[link]
    if m <= 0.0:
        return 0.0
    p_l, R_l = poses[link]
    c_w = tuple(p_l[i] + mat_vec(R_l, com)[i] for i in range(3))
    # a^T (R diag(I) R^T) a  ==  sum_k I_k * (R^T a)_k^2
    at = tuple(sum(R_l[k][i] * axis_w[k] for k in range(3)) for i in range(3))
    j_axis = ixx * at[0] ** 2 + iyy * at[1] ** 2 + izz * at[2] ** 2
    d = tuple(c_w[i] - origin_w[i] for i in range(3))
    along = sum(d[i] * axis_w[i] for i in range(3))
    perp2 = sum((d[i] - along * axis_w[i]) ** 2 for i in range(3))
    return j_axis + m * perp2


def joint_frequencies(u):
    """Per spring joint: (omega_local, omega_subtree, name, type, k, I_local).

    TWO FREQUENCIES, BECAUSE THEY ANSWER DIFFERENT QUESTIONS, and conflating
    them is how D-29 got this wrong the first time.

      omega_subtree  uses the inertia of everything distal to the joint, with
                     the distal joints locked. That is the SLOW mode -- the
                     whole outboard chain swinging as one body. It is what you
                     want for "how fast does the truss sway".

      omega_local    uses the child LINK's own inertia. That is the FAST mode:
                     the child oscillating against its immediate neighbours.

    THE TIMESTEP IS SET BY THE FAST MODE, so omega_local is the one that bounds
    dt, and it is the larger of the two whenever the child is light relative to
    what hangs off it. That is exactly the case for this model's 2-DOF gimbals:
    every revolute pair (`_fx`/`_fy`, `_pj1`/`_pj2`, `_abscission_x`/`_y`) is
    built from two 1-DOF joints separated by a near-massless intermediate link,
    and a light body between two stiff springs genuinely rings fast.

    D-29 called those numbers "an artefact of the measurement convention". That
    was wrong and is corrected here: the intermediate link is an artefact of
    how a 2-DOF gimbal is DECOMPOSED, but the stiff mode it creates is real and
    the solver has to integrate it.
    """
    poses = link_world_poses(u)
    kids = {}
    for jn, j in u.joint_info.items():
        kids.setdefault(j["parent"], []).append(jn)

    out = []
    for jn, j in u.joint_info.items():
        k = j["stiffness"]
        if k is None or k <= 0.0 or j["type"] not in ("revolute", "prismatic"):
            continue
        child = j["child"]
        if child not in poses:
            continue
        p_c, R_c = poses[child]
        ax = j["axis"] or (1.0, 0.0, 0.0)
        n = math.sqrt(sum(a * a for a in ax)) or 1.0
        axis_w = mat_vec(R_c, tuple(a / n for a in ax))

        subtree = [child]
        stack = [child]
        while stack:
            cur = stack.pop()
            for cj in kids.get(cur, []):
                nxt = u.joint_info[cj]["child"]
                subtree.append(nxt)
                stack.append(nxt)

        if j["type"] == "prismatic":
            i_local = u.link_info[child][0]
            i_sub = sum(u.link_info[l][0] for l in subtree)
        else:
            i_local = _axis_inertia(u, poses, child, axis_w, p_c)
            i_sub = sum(_axis_inertia(u, poses, l, axis_w, p_c)
                        for l in subtree)
        if i_local <= 0.0 or i_sub <= 0.0:
            continue
        w_local = math.sqrt(k / i_local)
        # Damping ratio OF THE FAST MODE. This is the column that decides
        # whether a large omega is a problem. The generator sizes every
        # canopy damper against the inertia the joint actually SWINGS (the
        # subtree -- see the note in _truss), so measured against the light
        # intermediate link the same damper is enormous: zeta comes out in the
        # thousands. An overdamped mode does not ring, it relaxes, so
        # omega*dt is not the constraint there.
        c = j.get("damping") or 0.0
        zeta = c / (2.0 * math.sqrt(k * i_local)) if i_local > 0 else 0.0
        out.append((w_local, math.sqrt(k / i_sub),
                    jn, j["type"], k, i_local, zeta))
    return out


def dynamic_links(u):
    """Links reached from a root through at least one non-fixed joint.

    Everything else is welded to the world and does not participate in the
    solver's dynamics, so including it in a mass ratio measures the greenhouse
    rather than the plant. The 200 kg structural link is the whole reason the
    raw ratio reads 6e6.
    """
    kids = {}
    has_parent = set()
    for jn, j in u.joint_info.items():
        kids.setdefault(j["parent"], []).append(jn)
        has_parent.add(j["child"])
    out = set()
    for r in [n for n in u.links if n not in has_parent]:
        stack = [(r, False)]
        while stack:
            cur, moving = stack.pop()
            if moving:
                out.add(cur)
            for jn in kids.get(cur, []):
                j = u.joint_info[jn]
                stack.append((j["child"],
                              moving or j["type"] != "fixed"))
    return out


def conditioning(u, target=0.3, dt_ref=1.0e-3):
    """Stiffest joint, its omega, and the largest dt meeting omega*dt <= target."""
    freqs = joint_frequencies(u)
    dyn = dynamic_links(u)
    masses = [u.link_info[l][0] for l in dyn if u.link_info[l][0] > 0.0]
    all_masses = [m for m, _i, _c in u.link_info.values() if m > 0.0]

    res = dict(target=target, dt_ref=dt_ref,
               n_spring_joints=len(freqs),
               mass_min=min(all_masses) if all_masses else 0.0,
               mass_max=max(all_masses) if all_masses else 0.0,
               dyn_mass_min=min(masses) if masses else 0.0,
               dyn_mass_max=max(masses) if masses else 0.0)
    res["mass_ratio"] = (res["mass_max"] / res["mass_min"]
                         if res["mass_min"] > 0 else 0.0)
    res["dyn_mass_ratio"] = (res["dyn_mass_max"] / res["dyn_mass_min"]
                             if res["dyn_mass_min"] > 0 else 0.0)
    if not freqs:
        res.update(worst=None, omega=0.0, dt_max=0.0, omega_dt_ref=0.0)
        return res
    w, _ws, jn, jt, k, ieff, zeta = max(freqs, key=lambda r: r[0])
    res.update(worst=jn, worst_type=jt, omega=w, k=k, i_eff=ieff,
               zeta=zeta, dt_max=target / w, omega_dt_ref=w * dt_ref)

    # The same numbers restricted to joints that can actually oscillate.
    osc = [r for r in freqs if r[6] < 1.0]
    if osc:
        w2, _s2, jn2, jt2, k2, ie2, z2 = max(osc, key=lambda r: r[0])
        res.update(osc_worst=jn2, osc_worst_type=jt2, osc_omega=w2,
                   osc_zeta=z2, osc_dt_max=target / w2)
    else:
        res.update(osc_worst=None, osc_omega=0.0, osc_dt_max=0.0)
    return res


def fruit_model_name(fruit_id):
    """Top-level SDF model name for a detachable fruit.

    Gazebo's DetachableJoint CREATES the joint it later removes, and its
    <child_model> must name a DIFFERENT model -- see detach_topic_for(). So a
    detachable fruit is its own model, and this is the one place its name is
    formed. make_detachable_sdf.py splits the fruit out under exactly this
    name; detach_supervisor.py never needs it (it addresses topics, not
    models), but a controller wanting /world/<w>/model/<name>/pose does.
    """
    return "fruit_" + fruit_id


def detach_topic_for(model_name, fruit_id):
    """The gz-transport topic that detaches ONE fruit.

    MUST be set explicitly on every DetachableJoint. MEASURED on this Fortress
    install: with <detach_topic> omitted the plugin derives its topics from the
    CHILD model, publishing state on /model/<child>/detachable_joint/state and
    listening on the matching detach topic. Fruit that shared a child would
    therefore share a topic, and one detach would drop every fruit listening on
    it. the development notes records the same trap for the joint's default naming. Deriving
    the topic from the fruit id instead makes it unique by construction.
    """
    return "/%s/%s/detach" % (model_name, fruit_id)


def section_modulus_bending(d):
    """Elastic section modulus of a solid circular section, Z = I/c.

    Z = (pi*d^4/64) / (d/2) = pi*d^3/32.  Bending stress is sigma = M/Z.
    """
    return math.pi * d ** 3 / 32.0


def detach_moments(data, cul_key):
    """Bending and twisting moments that detach THIS cultivar's fruit, in Nm.

    Implements the failure-stress transfer described in the YAML's `pedicel`
    block. detach_bending_moment_Nm was measured on ONE pedicel, named by
    pedicel.detach_moment_ref_cultivar. A moment is not transferable between
    specimens of different diameter -- it carries the section it was measured
    on -- but the failure STRESS is, so the stress is recovered from the
    reference measurement and re-applied through each cultivar's own section:

        sigma = M_ref / Z(d_ref),     M(cultivar) = sigma * Z(d)

    The reference cultivar reproduces its measured moment exactly. Set
    detach_moment_ref_cultivar to null (or omit it) to fall back to applying
    the measured moments unchanged to every cultivar -- the pre-D-29 behaviour,
    which leaves 5 of 10 cultivars undetachable. See D-29.
    """
    pdc = data["pedicel"]
    Mb = pdc["detach_bending_moment_Nm"]
    Mt = pdc["detach_twist_moment_Nm"]
    ref = pdc.get("detach_moment_ref_cultivar")
    if not ref:
        return Mb, Mt
    if ref not in data["cultivars"]:
        raise ValueError(
            "pedicel.detach_moment_ref_cultivar is '%s', which is not in the "
            "cultivar table (%s)" % (ref, ", ".join(data["cultivars"])))
    d_ref = data["cultivars"][ref]["pedicel_diameter_mm"] * 1e-3
    d_cul = data["cultivars"][cul_key]["pedicel_diameter_mm"] * 1e-3
    scale = section_modulus_bending(d_cul) / section_modulus_bending(d_ref)
    return Mb * scale, Mt * scale


def inertia_ellipsoid(m, a, b, c):
    """Solid ellipsoid with semi-axes a, b, c about its centre."""
    return (max(MIN_INERTIA, 0.2 * m * (b * b + c * c)),
            max(MIN_INERTIA, 0.2 * m * (a * a + c * c)),
            max(MIN_INERTIA, 0.2 * m * (a * a + b * b)))


def inertia_sphere(m, r):
    i = max(MIN_INERTIA, 0.4 * m * r * r)
    return (i, i, i)


def inertia_cylinder_z(m, r, h):
    """Cylinder, symmetry axis along local z, about its centre of mass."""
    ixx = max(MIN_INERTIA, m * (3.0 * r * r + h * h) / 12.0)
    izz = max(MIN_INERTIA, 0.5 * m * r * r)
    return (ixx, ixx, izz)


def inertia_box(m, x, y, z):
    return (max(MIN_INERTIA, m * (y * y + z * z) / 12.0),
            max(MIN_INERTIA, m * (x * x + z * z) / 12.0),
            max(MIN_INERTIA, m * (x * x + y * y) / 12.0))


# ---------------------------------------------------------------------------
# shell node layouts
# ---------------------------------------------------------------------------
def shell_nodes(lod, n_fib=42):
    """Unit direction vectors for the deformable shell nodes."""
    if lod == 2:
        # octahedron: +/-x, +/-y, +/-z
        return [(1, 0, 0), (-1, 0, 0), (0, 1, 0),
                (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    if lod == 3:
        # 8 cube vertices + 12 edge midpoints + 6 face centres = 26
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append((sx, sy, sz))
        for sa in (-1, 1):
            for sb in (-1, 1):
                pts.append((sa, sb, 0))
                pts.append((sa, 0, sb))
                pts.append((0, sa, sb))
        pts += [(1, 0, 0), (-1, 0, 0), (0, 1, 0),
                (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        return [vunit(p) for p in pts]

    # lod4: Fibonacci sphere, near-uniform for arbitrary N
    pts = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        z = 1.0 - (2.0 * i + 1.0) / n_fib
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = ga * i
        pts.append((r * math.cos(th), r * math.sin(th), z))
    return pts


# ---------------------------------------------------------------------------
# URDF writer
# ---------------------------------------------------------------------------
class Urdf(object):
    def __init__(self, name):
        self.name = name
        self.parts = []
        self.gazebo = []
        self.links = set()
        self.joints = set()
        self.n_dof = 0
        # Structured mirror of what was emitted, so the conditioning report
        # does not have to parse the XML back out of the string it just built.
        # Costs a dict entry per element and keeps the emitted text identical.
        self.link_info = {}     # name -> (mass, (ixx, iyy, izz), com)
        self.joint_info = {}    # name -> dict(...)

    # -- structural -------------------------------------------------------
    def link(self, name, mass=None, com=(0, 0, 0), inertia=None,
             visuals=(), collisions=()):
        if name in self.links:
            raise ValueError("duplicate link: " + name)
        self.links.add(name)
        self.link_info[name] = (0.0, (0.0, 0.0, 0.0), tuple(com))
        s = ['  <link name="%s">' % name]
        if mass is not None:
            m = max(MIN_MASS, mass)
            ixx, iyy, izz = inertia if inertia else inertia_sphere(m, 0.005)
            self.link_info[name] = (m, (ixx, iyy, izz), tuple(com))
            s.append('    <inertial>')
            s.append('      <origin xyz="%s" rpy="0 0 0"/>' % xyz(com))
            s.append('      <mass value="%s"/>' % fmt(m))
            s.append('      <inertia ixx="%s" ixy="0" ixz="0" '
                     'iyy="%s" iyz="0" izz="%s"/>'
                     % (fmt(ixx), fmt(iyy), fmt(izz)))
            s.append('    </inertial>')
        for v in visuals:
            s.append(self._geom_block("visual", v))
        for c in collisions:
            s.append(self._geom_block("collision", c))
        s.append('  </link>')
        self.parts.append("\n".join(s))

    def _geom_block(self, tag, g):
        o = g.get("origin", ((0, 0, 0), (0, 0, 0)))
        s = ['    <%s>' % tag,
             '      <origin xyz="%s" rpy="%s"/>' % (xyz(o[0]), xyz(o[1])),
             '      <geometry>']
        k = g["type"]
        if k == "sphere":
            s.append('        <sphere radius="%s"/>' % fmt(g["radius"]))
        elif k == "cylinder":
            s.append('        <cylinder radius="%s" length="%s"/>'
                     % (fmt(g["radius"]), fmt(g["length"])))
        elif k == "box":
            s.append('        <box size="%s"/>' % xyz(g["size"]))
        elif k == "mesh":
            sc = g.get("scale", (1, 1, 1))
            s.append('        <mesh filename="%s" scale="%s"/>'
                     % (g["filename"], xyz(sc)))
        s.append('      </geometry>')
        if tag == "visual" and "material" in g:
            mat = g["material"]
            s.append('      <material name="%s">' % mat[0])
            s.append('        <color rgba="%s %s %s %s"/>'
                     % (fmt(mat[1][0]), fmt(mat[1][1]),
                        fmt(mat[1][2]), fmt(mat[1][3] if len(mat[1]) > 3 else 1.0)))
            s.append('      </material>')
        s.append('    </%s>' % tag)
        return "\n".join(s)

    def joint(self, name, jtype, parent, child, origin=((0, 0, 0), (0, 0, 0)),
              axis=None, limit=None, damping=0.0, friction=0.0,
              stiffness=None, reference=0.0):
        if name in self.joints:
            raise ValueError("duplicate joint: " + name)
        self.joints.add(name)
        if jtype == "fixed":
            axis, limit, stiffness = None, None, None
        if jtype in ("revolute", "prismatic", "continuous"):
            self.n_dof += 1
        self.joint_info[name] = dict(
            type=jtype, parent=parent, child=child,
            xyz=tuple(origin[0]), rpy=tuple(origin[1]),
            axis=tuple(axis) if axis else None, stiffness=stiffness,
            damping=damping)
        s = ['  <joint name="%s" type="%s">' % (name, jtype),
             '    <parent link="%s"/>' % parent,
             '    <child link="%s"/>' % child,
             '    <origin xyz="%s" rpy="%s"/>' % (xyz(origin[0]), xyz(origin[1]))]
        if axis is not None:
            s.append('    <axis xyz="%s"/>' % xyz(axis))
        if limit is not None:
            s.append('    <limit lower="%s" upper="%s" effort="%s" '
                     'velocity="%s"/>'
                     % (fmt(limit[0]), fmt(limit[1]),
                        fmt(limit[2]), fmt(limit[3])))
        if jtype != "fixed":
            s.append('    <dynamics damping="%s" friction="%s"/>'
                     % (fmt(damping), fmt(friction)))
        s.append('  </joint>')
        self.parts.append("\n".join(s))

        # Spring behaviour is not expressible in URDF. These tags are copied
        # into the SDF joint on conversion. See README for the ros_control
        # fallback if your Gazebo build ignores them.
        if stiffness is not None and jtype != "fixed":
            self.gazebo.append(
                '  <gazebo reference="%s">\n'
                '    <implicitSpringDamper>true</implicitSpringDamper>\n'
                '    <springStiffness>%s</springStiffness>\n'
                '    <springReference>%s</springReference>\n'
                '  </gazebo>' % (name, fmt(stiffness), fmt(reference)))

    # -- gazebo surface ---------------------------------------------------
    def surface(self, link, mu1, mu2, kp, kd, min_depth=0.0005,
                max_vel=0.05, material=None, self_collide=False):
        s = ['  <gazebo reference="%s">' % link,
             '    <mu1>%s</mu1>' % fmt(mu1),
             '    <mu2>%s</mu2>' % fmt(mu2),
             '    <kp>%s</kp>' % fmt(kp),
             '    <kd>%s</kd>' % fmt(kd),
             '    <minDepth>%s</minDepth>' % fmt(min_depth),
             '    <maxVel>%s</maxVel>' % fmt(max_vel),
             '    <selfCollide>%s</selfCollide>'
             % ("true" if self_collide else "false")]
        if material:
            s.append('    <material>%s</material>' % material)
        s.append('  </gazebo>')
        self.gazebo.append("\n".join(s))

    def raw_gazebo(self, text):
        self.gazebo.append(text)

    def dumps(self, header_comment=""):
        out = ['<?xml version="1.0"?>']
        if header_comment:
            # "--" is not permitted inside an XML comment
            safe = header_comment.replace("--", "-")
            out.append("<!--\n%s\n-->" % safe)
        out.append('<robot name="%s">' % self.name)
        out.extend(self.parts)
        out.extend(self.gazebo)
        out.append('</robot>')
        return "\n".join(out) + "\n"


def calyx_sepal_geometry(a, c, embed_frac, n=5):
    """Positions and sizes for `n` calyx sepals on a fruit of equatorial
    semi-axis `a` and polar semi-axis `c`, in the FRUIT'S OWN axis-aligned
    frame (local +Z = the pole where the pedicel attaches).

    THE ONE PLACE THIS GEOMETRY IS DEFINED (D-51). `_calyx` (FruitBuilder,
    above) is the only in-process caller: it converts this into the
    visual-dict shape `Urdf.link()` wants, for the monolithic
    generate_plantation.py plant. `ua_ibvs_sim/fruit_field.py` needs the
    SAME geometry for the independently-spawned harvestable fruit
    (single_plant / tomato_plant_aoc), but cannot import this module --
    tomato_plantation_description is `ament_cmake`, exporting no Python
    package a `ua_ibvs_sim` node could import at runtime. Its copy is
    REQUIRED to reproduce this function's numbers exactly (same `n`, same
    0.55/0.42/0.10/0.006 shape constants, same use of `embed_frac`) and says
    so at its own definition. This is the closest this project can get to
    "one source" across an ament_cmake/ament_python boundary without
    restructuring the build; changing this function's numbers without also
    changing fruit_field's is exactly the D-43/D-46 failure mode this
    docstring exists to prevent.

    `embed_frac` (from tomato_biophysics.yaml `pedicel.fruit_pole_embed_frac`)
    is the SAME fraction that seats the fruit body on the pedicel tip
    (`_fruit_on_rachis`), so the calyx sits exactly at that tip by
    construction rather than by how close two independently-tuned numbers
    happened to land -- see D-51.

    Returns a list of `n` tuples
    `(x, y, z, roll, pitch, yaw, length, width, thickness)`.
    """
    out = []
    L = 0.55 * a
    r = 0.42 * a
    for i in range(n):
        th = i * (2.0 * math.pi / n)
        out.append((r * math.cos(th), r * math.sin(th), embed_frac * c,
                    0.0, -0.45, th,
                    L, 0.10 * a, 0.006 * a + 0.0008))
    return out


# ---------------------------------------------------------------------------
# fruit builder
# ---------------------------------------------------------------------------
class FruitBuilder(object):
    def __init__(self, data, args):
        self.d = data
        self.args = args
        self.annotations = []

    def properties(self, cul_key, stage_key, rng):
        cul = self.d["cultivars"][cul_key]
        st = self.d["ripeness_stages"][stage_key]

        d_eq = rng.gauss(cul["d_eq_mm"], cul["d_eq_sd_mm"]) * 1e-3
        d_eq = max(0.6 * cul["d_eq_mm"] * 1e-3, d_eq)
        a = 0.5 * d_eq                       # equatorial semi-axis
        c = a * cul["polar_ratio"]           # polar semi-axis

        # Mass scales with volume, so with the cube of the sampled diameter.
        scale = (d_eq / (cul["d_eq_mm"] * 1e-3)) ** 3
        mass = cul["mass_g"] * 1e-3 * scale

        E = st["E_MPa"] * 1e6 * cul.get("E_scale", 1.0)
        nu = st["nu"]
        zeta = max(0.08, 0.5 * st["tan_delta"])
        return dict(cul=cul, st=st, a=a, c=c, mass=mass, E=E, nu=nu,
                    zeta=zeta, d_eq=d_eq, cul_key=cul_key, stage_key=stage_key)

    # -- contact parameters (Hertz linearisation) -------------------------
    def contact(self, p):
        R = (p["a"] * p["a"] * p["c"]) ** (1.0 / 3.0)
        e_star = p["E"] / (1.0 - p["nu"] * p["nu"])
        d0 = self.args.contact_indentation
        kp = 2.0 * e_star * math.sqrt(R * d0)
        kd = 2.0 * p["zeta"] * math.sqrt(kp * max(p["mass"], 1e-4))
        return kp, kd

    def build(self, u, prefix, parent, origin, p, lod):
        """Attach a fruit to `parent`. Returns the name of the core link."""
        core = prefix + "_core"
        a, c, mass, E, nu = p["a"], p["c"], p["mass"], p["E"], p["nu"]
        rgb = list(p["st"]["rgb"]) + [1.0]
        mat = ("mat_" + p["stage_key"], rgb)
        mu = self.d["contact"]["mu_rubber"]
        kp, kd = self.contact(p)

        mesh_scale = None
        if self.args.meshes:
            mesh_scale = (2 * a, 2 * a, 2 * c)
            mesh_file = "package://tomato_plantation_description/meshes/" \
                        "fruit_%s.obj" % p["cul_key"]

        if lod <= 1:
            # ---------- rigid fruit -------------------------------------
            if mesh_scale:
                vis = [dict(type="mesh", filename=mesh_file,
                            scale=mesh_scale, material=mat)]
            else:
                vis = [dict(type="sphere", radius=a, material=mat)]
            col = [dict(type="sphere", radius=(a * a * c) ** (1.0 / 3.0))]
            u.link(core, mass=mass, inertia=inertia_ellipsoid(mass, a, a, c),
                   visuals=vis + self._calyx(c, a), collisions=col)
            u.joint(prefix + "_attach", "fixed", parent, core, origin=origin)
            if lod == 1:
                u.surface(core, mu, mu, kp, kd,
                          min_depth=self.args.contact_indentation * 0.25)
            else:
                u.surface(core, mu, mu, 1.0e6, 100.0)
            return core

        # ---------- deformable shell ------------------------------------
        nodes = shell_nodes(lod, self.args.shell_nodes)
        N = len(nodes)

        core_frac = 0.35
        m_core = mass * core_frac
        m_shell = mass * (1.0 - core_frac)
        m_node = m_shell / N          # split across the two aux links + node
        m_seg = m_node / 3.0

        R_mean = (a * a * c) ** (1.0 / 3.0)
        k_r = 4.0 * math.pi * E * R_mean / N
        k_t = k_r / (2.0 * (1.0 + nu))
        zeta = p["zeta"]
        c_r = 2.0 * zeta * math.sqrt(k_r * m_node)
        c_t = 2.0 * zeta * math.sqrt(k_t * m_node)

        lim_r_lo = -self.args.max_strain * R_mean
        lim_r_hi = 0.35 * self.args.max_strain * R_mean
        lim_t = 0.45 * self.args.max_strain * R_mean

        # core: an inner ellipsoid, so the shell nodes visually sit proud of it
        u.link(core, mass=m_core,
               inertia=inertia_ellipsoid(m_core, 0.62 * a, 0.62 * a, 0.62 * c),
               visuals=[dict(type="sphere", radius=0.62 * a,
                             material=mat)] + self._calyx(c, a),
               collisions=[dict(type="sphere", radius=0.55 * a)])
        u.joint(prefix + "_attach", "fixed", parent, core, origin=origin)
        u.surface(core, mu, mu, kp, kd)

        # Size the node spheres from the mean angular spacing on the shell
        # so neighbours just overlap: the fruit reads as a closed surface
        # rather than a scatter of beads. Self-collision is off, so the
        # overlap costs nothing.
        r_node = 0.55 * math.sqrt(4.0 * math.pi / N) * R_mean
        r_node = min(max(r_node, 0.12 * R_mean), 0.45 * R_mean)
        inset = max(0.55, 1.0 - r_node / R_mean)

        for j, n in enumerate(nodes):
            # ellipsoid surface point along direction n
            surf = (a * n[0] * inset, a * n[1] * inset, c * n[2] * inset)
            # true outward normal of the ellipsoid at that point
            nrm = vunit((surf[0] / (a * a), surf[1] / (a * a),
                         surf[2] / (c * c)))
            t1, t2 = orthonormal_basis(nrm)

            a1 = "%s_n%02d_a1" % (prefix, j)
            a2 = "%s_n%02d_a2" % (prefix, j)
            nd = "%s_n%02d" % (prefix, j)

            # Two massless-ish intermediate bodies would be numerically
            # fragile, so the node mass is split evenly across all three.
            for lname in (a1, a2):
                u.link(lname, mass=m_seg,
                       inertia=inertia_sphere(m_seg, r_node * 0.5),
                       com=surf)

            u.link(nd, mass=m_seg, com=surf,
                   inertia=inertia_sphere(m_seg, r_node),
                   visuals=[dict(type="sphere", radius=r_node,
                                 origin=(surf, (0, 0, 0)), material=mat)],
                   collisions=[dict(type="sphere", radius=r_node,
                                    origin=(surf, (0, 0, 0)))])

            # tangential 1
            u.joint("%s_n%02d_t1" % (prefix, j), "prismatic", core, a1,
                    axis=t1, damping=c_t,
                    limit=(-lim_t, lim_t, k_t * lim_t, 1.0),
                    stiffness=k_t)
            # tangential 2
            u.joint("%s_n%02d_t2" % (prefix, j), "prismatic", a1, a2,
                    axis=t2, damping=c_t,
                    limit=(-lim_t, lim_t, k_t * lim_t, 1.0),
                    stiffness=k_t)
            # radial
            u.joint("%s_n%02d_r" % (prefix, j), "prismatic", a2, nd,
                    axis=nrm, damping=c_r,
                    limit=(lim_r_lo, lim_r_hi,
                           k_r * abs(lim_r_lo), 1.0),
                    stiffness=k_r)

            u.surface(nd, mu, mu, kp / N * 3.0, kd / N * 3.0,
                      min_depth=self.args.contact_indentation * 0.2)

        return core

    def _calyx(self, c, a):
        """Five sepals plus a stub of pedicel. Small, but the calyx is the
        feature harvesting perception actually keys on.

        Thin wrapper around `calyx_sepal_geometry` (module level): this class
        builds URDF, so it converts that pure geometry into the visual-dict
        shape `Urdf.link()` expects. See `calyx_sepal_geometry`'s own
        docstring for why the geometry itself lives outside this class.
        """
        embed = self.d["pedicel"]["fruit_pole_embed_frac"]
        out = []
        for x, y, z, roll, pitch, yaw, length, width, thick in \
                calyx_sepal_geometry(a, c, embed):
            out.append(dict(
                type="box", size=(length, width, thick),
                origin=((x, y, z), (roll, pitch, yaw)),
                material=("mat_calyx", [0.16, 0.34, 0.11, 1.0])))
        return out


# ---------------------------------------------------------------------------
# plant builder
# ---------------------------------------------------------------------------
class PlantBuilder(object):
    """Builds one plant.

    canopy_dof controls how much of the CANOPY is compliant. Fruit LOD is
    independent of this -- a fruit can be fully deformable on a rigid vine.

      full   every internode, petiole, peduncle, rachis and pedicel is a
             spring. Physically the richest, ~700 DOF per plant. Use for
             single-plant contact and push-aside studies.
      truss  the stem and leaves are welded; trusses, pedicels and the
             abscission joints stay compliant. Fruit still swings and
             detaches when pushed, at roughly a tenth the DOF. This is the
             right default for harvesting work.
      rigid  the whole canopy is welded. Only fruit shells retain DOF.
             Use for perception dataset generation, where nothing moves.
    """

    def __init__(self, data, args, fruit_builder):
        self.d = data
        self.args = args
        self.fb = fruit_builder
        self.mode = getattr(args, "canopy_dof", "full")

    def _jt(self, part):
        """Joint type for a canopy part under the current compliance mode."""
        if self.mode == "full":
            return "revolute"
        if self.mode == "truss":
            return "fixed" if part in ("stem", "leaf") else "revolute"
        if self.mode == "presented":
            # Rigid vine AND rigid truss; compliant pedicel and abscission.
            #
            # This mode exists for simulators that do not honour revolute
            # joint springs. Gazebo Classic 11 is one: MEASURED there, the
            # prismatic springs inside a fruit shell hold correctly (shell
            # nodes sit 0.1 mm off centre), while revolute spring_stiffness on
            # the canopy has no effect at all - raising the peduncle and rachis
            # stiffness tenfold, from 200x to 2000x the bare Euler-Bernoulli
            # value, changed the settled truss shape by nothing measurable
            # (sum |theta| 1.97 rad vs 2.07 rad). The canopy joints behave as
            # free damped hinges, so a compliant truss does not droop, it hangs
            # flat against the stem and the crop stops being reachable.
            #
            # 'truss' would be the right mode on a solver that honours the
            # springs, and 'rigid' would fix the geometry but also freeze the
            # abscission joint, discarding the detachment model that is the
            # point of the package. This keeps the truss presented by
            # construction while leaving the fruit free to swing on its
            # pedicel and the knuckle free to carry its detachment moment.
            return "fixed" if part in ("stem", "leaf", "truss") else "revolute"
        return "fixed"

    def stem_spring(self, E, d, L):
        """Euler-Bernoulli torsional stiffness of one internode."""
        I = math.pi * (d ** 4) / 64.0
        return E * I / L

    def build(self, u, pid, parent, base_xyz, cul_key, rng):
        d = self.d
        cul = d["cultivars"][cul_key]
        stem = d["stem"]
        lay = d["layout"]
        pre = "p%02d" % pid

        root = pre + "_root"
        u.link(root, mass=0.02, inertia=inertia_sphere(0.02, 0.02))
        u.joint(pre + "_mount", "fixed", parent, root,
                origin=((base_xyz[0], base_xyz[1], base_xyz[2]),
                        (0, 0, rng.uniform(0, 2 * math.pi))))

        if getattr(self.args, "sim_backend", "none") == "gz":
            # Same lumping trap as the fruit's _attach joint, one level up.
            # `_mount` is fixed, so without this sdformat folds `p<NN>_root`
            # into `plantation_base` and make_detachable_sdf.py has no link to
            # cut the plant off at -- MEASURED: "plants promoted: 0" on a scene
            # with a plant in it, and the whole canopy stays welded into one
            # solver island. See ROS2_PORT/D-30.
            u.raw_gazebo(
                '  <gazebo reference="%s_mount">\n'
                '    <preserveFixedJoint>true</preserveFixedJoint>\n'
                '  </gazebo>' % pre)

        n_trusses = cul["trusses_per_plant"]
        n_lv0 = cul["leaves_to_first_truss"]
        n_lvb = cul["leaves_between_trusses"]
        n_internodes = n_lv0 + n_lvb * n_trusses

        if self.args.max_internodes > 0:
            n_internodes = min(n_internodes, self.args.max_internodes)

        E_stem = stem["E_MPa"] * 1e6
        rho = stem["rho"]
        d_base = stem["diameter_base_mm"] * 1e-3
        d_apex = stem["diameter_apex_mm"] * 1e-3

        # nodes at which a truss is initiated (sympodial: every n_lvb leaves
        # after the first inflorescence)
        truss_nodes = {}
        t = 0
        for i in range(n_internodes):
            if i >= n_lv0 and (i - n_lv0) % n_lvb == 0 and t < n_trusses:
                truss_nodes[i] = t
                t += 1

        prev = root
        phi = 0.0
        for i in range(n_internodes):
            f = i / float(max(1, n_internodes - 1))
            dia = d_base + (d_apex - d_base) * f
            L = max(0.02, rng.gauss(stem["internode_length_mm"] * 1e-3,
                                    stem["internode_length_sd_mm"] * 1e-3))
            m = rho * math.pi * (dia * 0.5) ** 2 * L
            k = self.stem_spring(E_stem, dia, L)

            # Growers clip the stem to the support string every few
            # internodes. Without this the vine collapses -- correctly, but
            # uselessly. The clip is a much stiffer spring, not a rigid joint,
            # so the plant still sways when the arm pushes it.
            clipped = (stem["clip_every_n_internodes"] > 0 and
                       i % stem["clip_every_n_internodes"] == 0 and i > 0)
            if clipped:
                k *= stem["clip_stiffness_multiplier"]

            zeta = stem["damping_ratio"]
            # rotational damping about the internode base
            J = m * L * L / 3.0
            cdamp = 2.0 * zeta * math.sqrt(max(k, 1e-6) * max(J, 1e-9))

            ax = "%s_i%02d_ax" % (pre, i)
            lk = "%s_i%02d" % (pre, i)
            u.link(ax, mass=0.2 * m, inertia=inertia_sphere(0.2 * m, dia))
            u.link(lk, mass=0.8 * m, com=(0, 0, L * 0.5),
                   inertia=inertia_cylinder_z(0.8 * m, dia * 0.5, L),
                   visuals=[dict(type="cylinder", radius=dia * 0.5, length=L,
                                 origin=((0, 0, L * 0.5), (0, 0, 0)),
                                 material=("mat_stem", [0.24, 0.40, 0.16, 1]))],
                   collisions=[dict(type="cylinder", radius=dia * 0.5,
                                    length=L,
                                    origin=((0, 0, L * 0.5), (0, 0, 0)))])

            z_off = 0.0 if i == 0 else prev_L
            lim = (-0.9, 0.9, max(1.0, k * 0.9), 2.0)
            jt = self._jt("stem")
            u.joint("%s_i%02d_fx" % (pre, i), jt, prev, ax,
                    origin=((0, 0, z_off), (0, 0, 0)), axis=(1, 0, 0),
                    limit=lim, damping=cdamp, stiffness=k)
            u.joint("%s_i%02d_fy" % (pre, i), jt, ax, lk,
                    axis=(0, 1, 0), limit=lim, damping=cdamp, stiffness=k)

            u.surface(lk, 0.7, 0.7, 5.0e5, 50.0,
                      material="Gazebo/Green")

            phi += lay["phyllotaxy_deg"] * DEG
            if self.args.leaves and i >= 2:
                lfn = "%s_i%02d_lf" % (pre, i)
                self._leaf(u, lfn, lk, L, phi, self._leaf_rng(lfn))

            if i in truss_nodes:
                self._truss(u, "%s_t%02d" % (pre, truss_nodes[i]), lk, L,
                            phi + math.pi, cul_key, truss_nodes[i], rng)

            prev = lk
            prev_L = L
        return n_internodes

    def _leaf_rng(self, name):
        """A per-leaf RNG stream, deliberately NOT the plant's own.

        WHY THIS IS NOT JUST `rng`. _leaf draws exactly one value (its droop
        angle). Taking that draw from the plant's shared stream makes every
        fruit downstream of it depend on WHETHER LEAVES WERE EMITTED AT ALL:
        --no-leaves skips the draw, --leaves makes it, and the stream shifts
        by one per leaf from that point on.

        MEASURED, and it is not a small effect. Regenerating
        arm_bench_plant.urdf with leaves re-enabled and nothing else changed
        moved 14 of 18 fruit diameters (e.g. p00_t00_f03 0.04093 -> 0.03009 m,
        a 26% change) and re-rolled 6 fruits' ripeness stage, which also drags
        E_Pa and bioyield_N with it. Those are ground-truth training labels.
        A scene feature that is supposed to be orthogonal to the fruit was
        silently resampling them.

        Seeding from (seed, leaf name) keeps leaf droop reproducible under
        --seed while making it invariant to what else the plant emits, so the
        fruit annotations depend only on the fruit.

        random.Random(str) is stable across runs and platforms: CPython
        seeds version-2 from the SHA-512 of the encoded string, not from
        hash(), so it is not affected by PYTHONHASHSEED.
        """
        return random.Random("%d:%s" % (self.args.seed, name))

    # -- compound leaf ----------------------------------------------------
    def _leaf(self, u, pre, parent, L, phi, rng):
        lf = self.d["leaf"]
        m = lf["mass_g"] * 1e-3
        Lp = lf["petiole_length_mm"] * 1e-3
        dp = lf["petiole_diameter_mm"] * 1e-3
        Ll = lf["compound_length_mm"] * 1e-3
        Lw = lf["compound_width_mm"] * 1e-3
        E = lf["E_MPa"] * 1e6
        # Turgor stiffens a pressurised petiole beyond the solid-cylinder
        # Euler-Bernoulli value. This is a tissue mechanism, not a stand-in
        # for hardware -- see leaf.turgor_multiplier in the YAML, which spells
        # out why that distinction matters and how the value was sized.
        k = leaf_petiole_stiffness(lf)
        J = m * Ll * Ll / 3.0
        cd = 2.0 * lf["damping_ratio"] * math.sqrt(max(k, 1e-6) * max(J, 1e-9))
        mat = ("mat_leaf", list(lf["rgb"]) + [1.0])

        ax = pre + "_ax"
        lk = pre
        u.link(ax, mass=0.1 * m, inertia=inertia_sphere(0.1 * m, 0.01))

        # ONE list of leaflets, used for BOTH the visual and the collision.
        # Before this, the visuals were 7 separate 0.9 mm laminae while the
        # collision was a single 0.405 x 0.208 x 0.010 m slab spanning the
        # whole envelope. The camera therefore saw a pinnate leaf with gaps a
        # gripper can reach through, and the planner saw a solid paddle. Both
        # cannot be right, and a perception model trained on one while planned
        # against the other learns an occlusion structure the planner does not
        # believe. Deriving both from this list makes them agree by
        # construction rather than by maintenance.
        t_col = lf["collision_thickness_mm"] * 1e-3
        leaflets = []
        n_pairs = 3
        for q in range(n_pairs):
            xq = Lp + Ll * (0.22 + 0.30 * q)
            ll = Ll * (0.30 - 0.05 * q)
            lw = Lw * (0.42 - 0.06 * q)
            for side in (-1, 1):
                leaflets.append(
                    ((ll, lw, 0.0009),
                     ((xq, side * lw * 0.55, -0.01 * q),
                      (0, 0.12, side * 0.35))))
        leaflets.append(((Ll * 0.30, Lw * 0.34, 0.0009),
                         ((Lp + Ll * 0.86, 0, -0.02), (0, 0.15, 0))))

        vis = [dict(type="cylinder", radius=dp * 0.5, length=Lp,
                    origin=((Lp * 0.5, 0, 0), (0, math.pi / 2, 0)),
                    material=("mat_stem", [0.24, 0.40, 0.16, 1]))]
        for size, origin in leaflets:
            vis.append(dict(type="box", size=size, origin=origin,
                            material=mat))

        # Same outline, inflated in thickness only: a 0.9 mm collision box is
        # easy to step through and gives ill-conditioned contact normals.
        col = [dict(type="cylinder", radius=dp * 0.5, length=Lp,
                    origin=((Lp * 0.5, 0, 0), (0, math.pi / 2, 0)))]
        for size, origin in leaflets:
            col.append(dict(type="box",
                            size=(size[0], size[1], max(size[2], t_col)),
                            origin=origin))

        u.link(lk, mass=0.9 * m, com=(Lp + Ll * 0.45, 0, 0),
               inertia=inertia_box(0.9 * m, Ll, Lw, 0.02),
               visuals=vis, collisions=col)

        droop = rng.uniform(*LEAF_DROOP_RANGE_RAD)
        lim = (-LEAF_JOINT_LIMIT_RAD, LEAF_JOINT_LIMIT_RAD,
               max(0.5, k * LEAF_JOINT_LIMIT_RAD), 2.0)
        jt = self._jt("leaf")
        u.joint(pre + "_j1", jt, parent, ax,
                origin=((0, 0, L * 0.92), (0, droop, phi)),
                axis=(0, 1, 0), limit=lim, damping=cd, stiffness=k)
        u.joint(pre + "_j2", jt, ax, lk,
                axis=(0, 0, 1), limit=lim, damping=cd, stiffness=k)
        u.surface(lk, 0.6, 0.6, lf["contact_stiffness_N_per_m"],
                  lf["contact_damping_N_s_per_m"], material="Gazebo/Green")

    # -- inflorescence / truss -------------------------------------------
    def _truss(self, u, pre, parent, L, phi, cul_key, truss_index, rng):
        d = self.d
        cul = d["cultivars"][cul_key]
        ped = d["peduncle"]
        pdc = d["pedicel"]
        lay = d["layout"]

        n_fruit = cul["fruits_per_truss"]
        if self.args.max_fruits_per_truss > 0:
            n_fruit = min(n_fruit, self.args.max_fruits_per_truss)

        # FRUIT SET DECLINES UP THE PLANT, and without this it does not.
        #
        # `fruits_per_truss` is a single cultivar mean, so every truss was
        # given the same count -- a plant whose youngest, highest truss carries
        # as much fruit as its oldest. That is not what an indeterminate
        # high-wire crop looks like: the upper trusses are younger, have had
        # less time to set, and are still competing with the growing point, so
        # fruit number falls with height while fruit on the lowest trusses is
        # both more numerous and riper. The ripeness half of that gradient was
        # already modelled (see base_stage just below); the NUMBER half was
        # not, so the two disagreed.
        #
        # --fruit-ramp F gives the topmost truss F x the cultivar's mean and
        # interpolates linearly down to the mean at truss 0, rounding to at
        # least one fruit. F = 1.0 restores the previous flat behaviour and is
        # the default, so no existing command changes what it produces.
        #
        # source: DERIVED. The shape is taken from the declining fruit-per-
        # truss gradient of the reference model in docs/crop_model_refs.md
        # (7,7,7,6,6,6,6,4,4,4,4,4 over 12 trusses, i.e. F ~ 0.57); the
        # cultivar mean it is anchored to is the cited one. See D-38.
        ramp = float(getattr(self.args, "fruit_ramp", 1.0))
        if ramp != 1.0:
            n_tr_span = max(1, cul["trusses_per_plant"] - 1)
            f = min(1.0, truss_index / float(n_tr_span))
            n_fruit = max(1, int(round(n_fruit * (1.0 + (ramp - 1.0) * f))))

        # Ripening runs basipetally down the plant: lower trusses (low index)
        # are older, hence riper. Within a truss the proximal fruit set first.
        stages = list(d["ripeness_stages"].keys())
        stages.sort(key=lambda s: d["ripeness_stages"][s]["index"])
        n_tr = max(1, cul["trusses_per_plant"] - 1)
        base_stage = (1.0 - truss_index / float(n_tr)) * (len(stages) - 1)

        Lped = ped["length_mm"] * 1e-3
        dped = ped["diameter_mm"] * 1e-3
        E_ped = ped["E_MPa"] * 1e6
        rho = ped["rho"]

        # Growers hang heavy trusses on plastic truss arches so the peduncle
        # cannot kink; without them the bare Euler-Bernoulli stalk is an order
        # of magnitude too weak to carry its own fruit and the truss folds
        # flat against the stem. Same treatment as the stem clips above, and
        # for the same reason. See peduncle.support_multiplier in the YAML.
        # Applied BEFORE the damping and limit are derived so that the
        # damping ratio and the effort limit stay consistent with the
        # stiffness they are computed from.
        support = ped.get("support_multiplier", 1.0)

        m_ped = rho * math.pi * (dped * 0.5) ** 2 * Lped
        k_ped = E_ped * math.pi * dped ** 4 / 64.0 / Lped * support

        # The rachis length is needed here, before the peduncle damping, to
        # know what the peduncle is actually carrying. (It is used again below
        # to lay the segments out; both uses must agree, hence computed once.)
        Lr = cul["rachis_length_mm"] * 1e-3
        Lr_min = n_fruit * (cul["d_eq_mm"] * 1e-3 * 0.5) * 1.03
        Lr = max(Lr, Lr_min)
        m_fruit = cul["mass_g"] * 1e-3

        # DAMP AGAINST WHAT THE JOINT ACTUALLY SWINGS, NOT AGAINST THE SEGMENT.
        # c = 2*zeta*sqrt(k*J) is only the intended zeta if J is the inertia
        # the joint really has to move. Sizing it on the peduncle's own stalk
        # (m_ped*Lped^2/3 = 6.8e-7 kg m^2) while the joint is in fact swinging
        # an entire loaded truss (0.23 kg at a ~0.155 m lever = 5.6e-3 kg m^2)
        # understates J by four orders of magnitude, so the delivered damping
        # ratio is sqrt(6.8e-7/5.6e-3) = 1.1% of the requested one.
        #
        # MEASURED with the segment-only form: zeta came out 0.0039 against the
        # 0.35 the YAML asks for. The truss became an essentially undamped
        # pendulum - it rang at +/-0.35 rad indefinitely and never settled, so
        # every fruit position read out of the scene was a point on an
        # oscillation rather than an equilibrium. Nothing about the stiffness
        # was wrong; the energy simply had nowhere to go.
        J_truss = (n_fruit * m_fruit + m_ped) * (Lped + Lr * 0.5) ** 2
        cd = 2.0 * 0.35 * math.sqrt(max(k_ped, 1e-6) * max(J_truss, 1e-9))
        stem_mat = ("mat_stem", [0.24, 0.40, 0.16, 1])

        ax = pre + "_pax"
        pl = pre + "_ped"
        u.link(ax, mass=0.15 * m_ped, inertia=inertia_sphere(0.15 * m_ped, 0.005))
        u.link(pl, mass=0.85 * m_ped, com=(Lped * 0.5, 0, 0),
               inertia=inertia_cylinder_z(0.85 * m_ped, dped * 0.5, Lped),
               visuals=[dict(type="cylinder", radius=dped * 0.5, length=Lped,
                             origin=((Lped * 0.5, 0, 0), (0, math.pi / 2, 0)),
                             material=stem_mat)],
               collisions=[dict(type="cylinder", radius=dped * 0.5,
                                length=Lped,
                                origin=((Lped * 0.5, 0, 0),
                                        (0, math.pi / 2, 0)))])

        droop = lay["truss_droop_deg"] * DEG
        # Per-segment droop of the rachis. Read from the layout block so it
        # stays coupled to truss_droop_deg and peduncle.support_multiplier -
        # the three together decide whether the truss is presented or hanging
        # flat against the stem. See the YAML.
        rachis_pitch = lay.get("rachis_pitch_rad", 0.12)
        lim = (-1.6, 1.6, max(1.0, k_ped * 1.6), 2.0)
        jt = self._jt("truss")
        u.joint(pre + "_pj1", jt, parent, ax,
                origin=((0, 0, L * 0.55), (0, droop, phi)),
                axis=(0, 1, 0), limit=lim, damping=cd, stiffness=k_ped)
        u.joint(pre + "_pj2", jt, ax, pl,
                axis=(0, 0, 1), limit=lim, damping=cd, stiffness=k_ped)

        # rachis: one segment per fruit, so the truss droops progressively
        # under load exactly as a real one does.
        # Lr was computed above, before the peduncle damping, because the
        # peduncle needs to know the length of what it carries. A rachis must
        # be long enough that same-side neighbours (fruit f and f+2, which
        # hang on the SAME side of the axis) do not occupy the same space:
        # their separation is 2*0.9*seg, so seg >= 1.03 * radius.
        seg = Lr / n_fruit
        drach = dped * 0.8
        # The arch supports the rachis along its length, not just the
        # peduncle, so it carries the same multiplier - a bare rachis segment
        # is 0.028 N m/rad against the ~0.16 N m its distal fruit apply.
        k_r = E_ped * math.pi * drach ** 4 / 64.0 / seg * support
        prev = pl
        prev_len = Lped

        for f in range(n_fruit):
            m_seg = rho * math.pi * (drach * 0.5) ** 2 * seg
            # Same correction as the peduncle: rachis joint f swings every
            # fruit DISTAL to it, not just its own 0.1 g of stalk. Damping it
            # against the segment alone leaves the outer truss ringing for the
            # same reason, and the error grows toward the base where the
            # carried load is largest.
            n_dist = n_fruit - f
            lever = seg * (n_dist + 1) * 0.5
            J_dist = (n_dist * m_fruit + m_seg) * lever ** 2
            cdr = 2.0 * 0.35 * math.sqrt(max(k_r, 1e-6) * max(J_dist, 1e-9))
            rax = "%s_r%02d_ax" % (pre, f)
            rlk = "%s_r%02d" % (pre, f)
            u.link(rax, mass=0.15 * m_seg,
                   inertia=inertia_sphere(0.15 * m_seg, 0.004))
            u.link(rlk, mass=0.85 * m_seg, com=(seg * 0.5, 0, 0),
                   inertia=inertia_cylinder_z(0.85 * m_seg, drach * 0.5, seg),
                   visuals=[dict(type="cylinder", radius=drach * 0.5,
                                 length=seg,
                                 origin=((seg * 0.5, 0, 0),
                                         (0, math.pi / 2, 0)),
                                 material=stem_mat)])
            rlim = (-1.2, 1.2, max(0.5, k_r * 1.2), 2.0)
            u.joint("%s_r%02d_j1" % (pre, f), self._jt("truss"), prev, rax,
                    origin=((prev_len, 0, 0), (0, 0.12, 0)),
                    axis=(0, 1, 0), limit=rlim, damping=cdr, stiffness=k_r)
            u.joint("%s_r%02d_j2" % (pre, f), self._jt("truss"), rax, rlk,
                    axis=(0, 0, 1), limit=rlim, damping=cdr, stiffness=k_r)

            # ripeness: older (proximal) fruit on an older truss is riper
            si = base_stage - 0.9 * (f / float(max(1, n_fruit - 1)))
            si += rng.gauss(0.0, 0.45)
            si = int(round(min(len(stages) - 1, max(0, si))))
            stage_key = stages[si]

            # Total pitch of this rachis segment below horizontal. Fruit
            # hangs under GRAVITY, not along the drooping rachis frame, so
            # the pedicel origin cancels this out.
            cum_pitch = droop + rachis_pitch * (f + 1)
            self._fruit_on_rachis(u, "%s_f%02d" % (pre, f), rlk, seg,
                                  cul_key, stage_key, f, rng, cum_pitch)
            prev = rlk
            prev_len = seg

    def _fruit_on_rachis(self, u, pre, parent, seg, cul_key, stage_key,
                         f_index, rng, cum_pitch=0.0):
        d = self.d
        cul = d["cultivars"][cul_key]
        pdc = d["pedicel"]
        Lp = cul["pedicel_length_mm"] * 1e-3
        dp = cul["pedicel_diameter_mm"] * 1e-3
        E = pdc["E_MPa"] * 1e6
        rho = pdc["rho"]
        az = pdc["abscission_zone_fraction"]
        stem_mat = ("mat_stem", [0.24, 0.40, 0.16, 1])

        m = rho * math.pi * (dp * 0.5) ** 2 * Lp
        I_ped = math.pi * dp ** 4 / 64.0
        k = E * I_ped / Lp
        cd = 2.0 * 0.4 * math.sqrt(max(k, 1e-6) * max(m * Lp ** 2 / 3.0, 1e-9))

        # A tomato inflorescence is a scorpioid cyme: successive fruit are
        # borne alternately on either side of the rachis and splay outward,
        # which is what stops a 6-fruit truss from being a single vertical
        # stack of interpenetrating spheres. The splay is a ROLL about the
        # rachis axis -- rotating about the hang axis would displace nothing.
        splay = self.args.truss_splay_deg * DEG
        side = splay * (1.0 if (f_index % 2) else -1.0)
        side += rng.gauss(0.0, 0.10)
        yaw = rng.gauss(0.0, 0.15)

        ax = pre + "_pax"
        p1 = pre + "_ped1"          # rachis -> abscission zone
        akn = pre + "_knuckle"
        p2 = pre + "_ped2"          # abscission zone -> calyx

        L1 = Lp * az
        L2 = Lp * (1.0 - az)

        u.link(ax, mass=0.1 * m, inertia=inertia_sphere(0.1 * m, 0.003))
        u.link(p1, mass=0.5 * m, com=(0, 0, -L1 * 0.5),
               inertia=inertia_cylinder_z(0.5 * m, dp * 0.5, L1),
               visuals=[dict(type="cylinder", radius=dp * 0.5, length=L1,
                             origin=((0, 0, -L1 * 0.5), (0, 0, 0)),
                             material=stem_mat)])
        u.link(akn, mass=0.1 * m, inertia=inertia_sphere(0.1 * m, dp))
        u.link(p2, mass=0.3 * m, com=(0, 0, -L2 * 0.5),
               inertia=inertia_cylinder_z(0.3 * m, dp * 0.62, L2),
               visuals=[dict(type="cylinder", radius=dp * 0.62, length=L2,
                             origin=((0, 0, -L2 * 0.5), (0, 0, 0)),
                             material=stem_mat)])

        lim = (-1.5, 1.5, max(0.3, k * 1.5), 2.0)
        jt = self._jt("pedicel")
        u.joint(pre + "_pj1", jt, parent, ax,
                origin=((seg * 0.9, 0, 0), (side, -cum_pitch, yaw)),
                axis=(1, 0, 0), limit=lim, damping=cd, stiffness=k)
        u.joint(pre + "_pj2", jt, ax, p1,
                axis=(0, 1, 0), limit=lim, damping=cd, stiffness=k)

        # ---- abscission zone ("knuckle") --------------------------------
        # This is the joint a harvester breaks.
        #
        # THE BEAM LENGTH IS THE ZONE, NOT THE PEDICEL. Euler-Bernoulli gives
        # k = E*I/L, and L is the length of the compliant span. The abscission
        # zone is an anatomically distinct band a few millimetres across
        # (pedicel.abscission_zone_length_mm), NOT the whole pedicel. Using the
        # pedicel's full length and then multiplying by an arbitrary 0.35 "the
        # knuckle is weak" factor -- which is what this did before -- understated
        # the stiffness by Lp/(0.35*L_zone), a factor of 27 on the round
        # cultivar. MEASURED consequence: k_knuckle came out 0.0106 Nm/rad, so
        # the spring could develop at most 0.0106 * 1.2 = 0.0128 Nm at its joint
        # limit against a detach_bending_moment_Nm of 0.14 -- 11x short. No
        # reachable joint angle could ever detach a fruit. With the zone's own
        # extent, k = 0.289 Nm/rad and detachment arrives at 0.49 rad,
        # comfortably inside the +/-1.2 rad limit.
        #
        # WHAT THE effort LIMIT IS AND IS NOT. `effort` on a URDF joint clamps
        # the torque an ACTUATOR may command through it. The knuckle has no
        # actuator: it is a passive spring-damper. So effort=Mb DOCUMENTS the
        # detachment threshold in the file where a reader will look for it, and
        # does nothing mechanically -- it will not stop, break, or even notice
        # the joint being driven past Mb by contact. Nothing in URDF or SDF
        # separates a body at a threshold. The mechanism that actually detaches
        # the fruit is the DetachableJoint plus detach_supervisor.py (Phase 2);
        # until that is wired up, this joint just bends.
        # Per-cultivar, transferred from the reference measurement through the
        # failure stress rather than reused as a constant -- see detach_moments
        # and D-29. On the reference cultivar this is exactly the measured
        # 0.14 Nm; on a grape pedicel it is 0.021 Nm, because a 1.9 mm section
        # cannot carry what a 3.6 mm one can.
        Mb, Mt = detach_moments(d, cul_key)
        L_zone = pdc["abscission_zone_length_mm"] * 1e-3
        k_kn = E * I_ped / L_zone
        lim_kn = ABSCISSION_JOINT_LIMIT_RAD
        u.joint(pre + "_abscission_x", self._jt("pedicel"), p1, akn,
                origin=((0, 0, -L1), (0, 0, 0)), axis=(1, 0, 0),
                limit=(-lim_kn, lim_kn, Mb, 3.0),
                damping=cd * 0.5, stiffness=k_kn)
        u.joint(pre + "_abscission_y", self._jt("pedicel"), akn, p2,
                axis=(0, 1, 0),
                limit=(-lim_kn, lim_kn, Mb, 3.0),
                damping=cd * 0.5, stiffness=k_kn)

        p = self.fb.properties(cul_key, stage_key, rng)
        lod = self.args.lod
        key = pre
        if key in self.args._promote:
            lod = self.args.deformable_lod

        # ONE embed fraction for both the fruit's own seating on the pedicel
        # tip and the calyx's position ON the fruit (`_calyx`, below) --
        # `pedicel.fruit_pole_embed_frac` in tomato_biophysics.yaml. These were
        # two independently-chosen numbers (0.92 here, 0.86 in `_calyx`) until
        # D-51 found the calyx -- the actual anatomical attachment feature --
        # sat 0.06*c short of the pedicel's true end because of it.
        embed = pdc["fruit_pole_embed_frac"]
        core = self.fb.build(u, pre, p2,
                             ((0, 0, -(L2 + p["c"] * embed)), (0, 0, 0)),
                             p, lod)

        # ---- detachment wiring ------------------------------------------
        # The knuckle joints above BEND; nothing in URDF or SDF makes them
        # BREAK. Separation is a simulator feature, and which one is available
        # depends on the backend, so it is selected explicitly rather than
        # emitting both and hoping. See --sim-backend.
        backend = getattr(self.args, "sim_backend", "none")
        model_name = self.args.name
        fruit_model = fruit_model_name(pre)
        detach_topic = detach_topic_for(model_name, pre)
        attach_joint = pre + "_attach"

        if backend == "gz":
            # Gazebo Sim (Fortress here, gz-sim 6.18). The plugin lives in the
            # PARENT model and names the child by model+link. It CREATES the
            # connection, so the fruit must NOT also be joined to the pedicel
            # by an ordinary joint -- make_detachable_sdf.py removes
            # `attach_joint` and promotes the fruit to its own model when it
            # converts this URDF to the SDF that actually gets spawned.
            #
            # A bare <gazebo> block (no `reference`) lands at model scope on
            # conversion, which is what puts the plugin in the right place.
            # VERIFIED with `ign sdf -p` on this install.
            u.raw_gazebo(
                '  <gazebo>\n'
                '    <plugin filename="ignition-gazebo-detachable-joint-system"\n'
                '            name="ignition::gazebo::systems::DetachableJoint">\n'
                '      <parent_link>%s</parent_link>\n'
                '      <child_model>%s</child_model>\n'
                '      <child_link>%s</child_link>\n'
                '      <detach_topic>%s</detach_topic>\n'
                '    </plugin>\n'
                '  </gazebo>' % (p2, fruit_model, core, detach_topic))

            # WITHOUT THIS THE FRUIT DOES NOT SURVIVE THE CONVERSION.
            # sdformat's URDF parser LUMPS a fixed joint's child into its
            # parent link. MEASURED on the bench scene: 250 URDF links became
            # 127 SDF links and `p00_t00_f00_core` did not exist at all -- its
            # mass and geometry had been folded into `p00_t00_f00_ped2`. The
            # DetachableJoint above would then name a <child_link> that is not
            # in the file, and there would be nothing left to split out.
            #
            # Of the two tags sdformat offers, only this one is right.
            # MEASURED, same install: <disableFixedJointLumping> keeps the link
            # but rewrites the joint as REVOLUTE, silently adding a DOF per
            # fruit; <preserveFixedJoint> keeps the link AND keeps the joint
            # fixed. The joint itself is then removed by
            # make_detachable_sdf.py, because the plugin -- not a joint -- is
            # what holds a detachable fruit on.
            u.raw_gazebo(
                '  <gazebo reference="%s">\n'
                '    <preserveFixedJoint>true</preserveFixedJoint>\n'
                '  </gazebo>' % attach_joint)

        self.fb.annotations.append(dict(
            id=pre, core_link=core, cultivar=cul_key,
            common_name=cul["common_name"], ripeness=stage_key,
            ripeness_index=d["ripeness_stages"][stage_key]["index"],
            lod=lod,
            diameter_m=round(p["d_eq"], 5),
            mass_kg=round(p["mass"], 5),
            E_Pa=round(p["E"], 1),
            bioyield_N=d["ripeness_stages"][stage_key]["bioyield_N"],
            # DERIVED FROM Mb, not restated from the cultivar table.
            # `cultivars.<c>.detach_force_N` was a second, independently
            # maintained number for the same physical fact, and on Bathiya the
            # two disagreed by 6.3x (declared 14.0 N against Mb/lever = 2.23 N).
            # Mb already carries the failure-stress transfer through this
            # cultivar's own section modulus (see detach_moments), so the force
            # is just Mb over the lever the fruit actually hangs on -- the
            # knuckle-to-calyx span L2. One source, no drift. See D-43.
            detach_force_N=round(Mb / max(L2, 1e-6), 4),
            # Per-fruit thresholds, so a supervisor does not have to re-derive
            # them from the cultivar table at runtime.
            detach_bending_moment_Nm=round(Mb, 6),
            detach_twist_moment_Nm=round(Mt, 6),
            knuckle_stiffness_Nm_per_rad=round(k_kn, 6),
            # Everything a controller or supervisor needs to act on this fruit,
            # so nothing downstream has to rebuild names by string-munging.
            # The two abscission joints are the x/y pair of one 2-DOF knuckle:
            # the bending moment is their resultant, not either one alone.
            abscission_joint=[pre + "_abscission_x", pre + "_abscission_y"],
            attach_joint=attach_joint,
            detach_topic=detach_topic,
            detach_model=fruit_model,
            sim_backend=backend))


# ---------------------------------------------------------------------------
# greenhouse structure
# ---------------------------------------------------------------------------
def build_structure(u, data, args, n_rows, row_len):
    lay = data["layout"]
    base = "plantation_base"
    u.link("world")
    u.link(base, mass=50.0,
           inertia=inertia_box(50.0, 4, 4, 0.05))
    u.joint("world_joint", "fixed", "world", base)

    grey = ("mat_steel", [0.55, 0.57, 0.60, 1.0])
    slabm = ("mat_slab", [0.86, 0.84, 0.72, 1.0])
    concrete = ("mat_floor", [0.72, 0.71, 0.68, 1.0])

    parts_v = [dict(type="box", size=(row_len + 2.0,
                                      n_rows * lay["row_pitch_m"] + 2.0, 0.02),
                    origin=((row_len * 0.5, 0, -0.01), (0, 0, 0)),
                    material=concrete)]
    parts_c = [dict(type="box", size=(row_len + 2.0,
                                      n_rows * lay["row_pitch_m"] + 2.0, 0.02),
                    origin=((row_len * 0.5, 0, -0.01), (0, 0, 0)))]

    for r in range(n_rows):
        y = r * lay["row_pitch_m"]
        h = lay["slab_height_m"]
        # hanging gutter + rockwool slab
        parts_v.append(dict(type="box", size=(row_len, 0.24, 0.06),
                            origin=((row_len * 0.5, y, h - 0.03), (0, 0, 0)),
                            material=grey))
        parts_c.append(dict(type="box", size=(row_len, 0.24, 0.06),
                            origin=((row_len * 0.5, y, h - 0.03), (0, 0, 0))))
        parts_v.append(dict(type="box",
                            size=(row_len, lay["slab_size_m"][1],
                                  lay["slab_size_m"][2]),
                            origin=((row_len * 0.5, y,
                                     h + lay["slab_size_m"][2] * 0.5),
                                    (0, 0, 0)),
                            material=slabm))
        # heating pipes / trolley rails
        for s in (-1, 1):
            yy = y + s * lay["heating_rail_spacing_m"] * 0.5
            parts_v.append(dict(type="cylinder",
                                radius=lay["heating_rail_diameter_m"] * 0.5,
                                length=row_len,
                                origin=((row_len * 0.5, yy,
                                         lay["heating_rail_height_m"]),
                                        (0, math.pi / 2, 0)),
                                material=grey))
            parts_c.append(dict(type="cylinder",
                                radius=lay["heating_rail_diameter_m"] * 0.5,
                                length=row_len,
                                origin=((row_len * 0.5, yy,
                                         lay["heating_rail_height_m"]),
                                        (0, math.pi / 2, 0))))
        # overhead support wire
        parts_v.append(dict(type="cylinder", radius=0.003, length=row_len,
                            origin=((row_len * 0.5, y,
                                     lay["support_wire_height_m"]),
                                    (0, math.pi / 2, 0)),
                            material=grey))

    u.link("greenhouse_structure", mass=200.0,
           inertia=inertia_box(200.0, row_len, 4, 4),
           visuals=parts_v, collisions=parts_c)
    u.joint("structure_joint", "fixed", base, "greenhouse_structure")
    u.surface("greenhouse_structure", 0.8, 0.8, 1.0e7, 1.0e3,
              material="Gazebo/Grey")
    return base


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def make_parser():
    """The generator's CLI, factored out so other tools can build the SAME
    scene without shelling out or writing a file. check_physics.py's
    --max-step-size mode parses generator flags with this and then calls
    build_scene(), so "the scene as configured" means exactly what it means
    here rather than an approximation of it."""
    here = os.path.dirname(os.path.abspath(__file__))
    default_yaml = os.path.join(here, "..", "config", "tomato_biophysics.yaml")

    ap = argparse.ArgumentParser(
        description="Generate a tomato plantation URDF with deformable fruit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default=default_yaml)
    ap.add_argument("--out", default="plantation.urdf")
    ap.add_argument("--name", default="tomato_plantation")
    ap.add_argument("--cultivar", default="round",
                    help="cultivar key, 'all' to cycle through every one, "
                         "or a comma-separated list")
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--plants-per-row", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)

    ap.add_argument("--lod", type=int, default=1, choices=[0, 1, 2, 3, 4],
                    help="detail level for the bulk of the fruit")
    ap.add_argument("--deformable-count", type=int, default=0,
                    help="how many fruit to promote to --deformable-lod")
    ap.add_argument("--deformable-lod", type=int, default=3,
                    choices=[2, 3, 4])
    ap.add_argument("--shell-nodes", type=int, default=42,
                    help="node count for lod4 (Fibonacci sphere)")
    ap.add_argument("--max-strain", type=float, default=0.22,
                    help="radial travel limit as a fraction of mean radius; "
                         "0.22 is roughly the rupture strain of ripe tissue")
    ap.add_argument("--contact-indentation", type=float, default=0.002,
                    help="reference indentation d0 for the Hertz "
                         "linearisation, metres")

    ap.add_argument("--single-fruit", action="store_true",
                    help="emit one isolated fruit instead of a plantation")
    ap.add_argument("--stage", default="red",
                    help="ripeness stage for --single-fruit")

    ap.add_argument("--truss-splay-deg", type=float, default=34.0,
                    help="how far fruit splay off the rachis axis; lower "
                         "values pack the truss more tightly")
    ap.add_argument("--canopy-dof", default="full",
                    choices=["full", "truss", "presented", "rigid"],
                    help="how much of the canopy is compliant; fruit LOD is "
                         "independent of this. 'presented' = rigid vine and "
                         "rigid truss, compliant pedicel and abscission - use "
                         "it on simulators that ignore revolute joint springs "
                         "(Gazebo Classic does), where 'truss' collapses flat")
    ap.add_argument("--sim-backend", default="none",
                    choices=["none", "gz"],
                    help="how fruit detachment is wired. 'gz' emits an "
                         "ignition::gazebo::systems::DetachableJoint per fruit "
                         "with a per-fruit detach topic (Fortress / gz-sim); "
                         "the URDF must then be converted with "
                         "make_detachable_sdf.py, which promotes each fruit to "
                         "its own model as that plugin requires. 'none' emits "
                         "no detachment wiring at all and reproduces "
                         "pre-detachment scenes bit-for-bit.")
    ap.add_argument("--no-leaves", dest="leaves", action="store_false")
    ap.add_argument("--meshes", action="store_true",
                    help="reference generated OBJ meshes for fruit visuals")
    ap.add_argument("--max-internodes", type=int, default=0,
                    help="cap internode count (0 = full plant)")
    ap.add_argument("--max-fruits-per-truss", type=int, default=0)
    ap.add_argument("--fruit-ramp", type=float, default=1.0,
                    help="fruit set on the TOPMOST truss as a fraction of the "
                         "cultivar mean, interpolated linearly down to the "
                         "mean at truss 0. 1.0 (default) = flat, i.e. the "
                         "previous behaviour. See D-38.")
    ap.add_argument("--annotations", default="",
                    help="write a JSON ground-truth sidecar here")
    ap.set_defaults(leaves=True)
    return ap


def build_scene(args, data):
    """Build the whole scene in memory. Returns (Urdf, FruitBuilder)."""
    rng = random.Random(args.seed)
    fb = FruitBuilder(data, args)
    pb = PlantBuilder(data, args, fb)
    args._promote = set()

    u = Urdf(args.name)

    # ---------------- single fruit ---------------------------------------
    if args.single_fruit:
        cul = args.cultivar if args.cultivar != "all" else "round"
        u.link("world")
        u.link("fruit_mount", mass=0.05, inertia=inertia_sphere(0.05, 0.01),
               visuals=[dict(type="cylinder", radius=0.004, length=0.05,
                             origin=((0, 0, 0.025), (0, 0, 0)),
                             material=("mat_stem", [0.24, 0.4, 0.16, 1]))])
        u.joint("mount_joint", "fixed", "world", "fruit_mount",
                origin=((0, 0, 0.30), (0, 0, 0)))
        p = fb.properties(cul, args.stage, rng)
        lod = args.lod
        fb.build(u, "fruit", "fruit_mount", ((0, 0, -p["c"]), (0, 0, 0)),
                 p, lod)
        fb.annotations.append(dict(id="fruit", cultivar=cul,
                                   ripeness=args.stage, lod=lod,
                                   diameter_m=round(p["d_eq"], 5),
                                   mass_kg=round(p["mass"], 5),
                                   E_Pa=round(p["E"], 1)))
    else:
        # ------------- plantation ----------------------------------------
        lay = data["layout"]
        if args.cultivar == "all":
            cul_list = list(data["cultivars"].keys())
        else:
            cul_list = [c.strip() for c in args.cultivar.split(",")]
        for c in cul_list:
            if c not in data["cultivars"]:
                sys.exit("unknown cultivar '%s'. available: %s"
                         % (c, ", ".join(data["cultivars"].keys())))

        row_len = max(1.0, args.plants_per_row * lay["in_row_plant_spacing_m"])
        base = build_structure(u, data, args, args.rows, row_len)

        # Two passes: the first discovers fruit ids so a deterministic subset
        # can be promoted to the deformable LOD, the second actually builds.
        if args.deformable_count > 0:
            probe = Urdf("probe")
            probe_fb = FruitBuilder(data, args)
            probe_pb = PlantBuilder(data, args, probe_fb)
            probe.link("probe_root")
            pr = random.Random(args.seed)
            pid = 0
            for r in range(args.rows):
                for i in range(args.plants_per_row):
                    cul = cul_list[pid % len(cul_list)]
                    probe_pb.build(probe, pid, "probe_root",
                                   (i * lay["in_row_plant_spacing_m"],
                                    r * lay["row_pitch_m"],
                                    lay["slab_height_m"]), cul, pr)
                    pid += 1
            ids = [a["id"] for a in probe_fb.annotations]
            # prefer ripe, reachable fruit -- those are the ones a harvesting
            # controller will actually contact
            ripe = [a["id"] for a in probe_fb.annotations
                    if a["ripeness_index"] >= 4]
            pool = ripe if len(ripe) >= args.deformable_count else ids
            pr2 = random.Random(args.seed + 1)
            args._promote = set(pr2.sample(pool,
                                           min(args.deformable_count,
                                               len(pool))))

        pid = 0
        rng = random.Random(args.seed)
        for r in range(args.rows):
            for i in range(args.plants_per_row):
                cul = cul_list[pid % len(cul_list)]
                pb.build(u, pid, base,
                         (i * lay["in_row_plant_spacing_m"],
                          r * lay["row_pitch_m"],
                          lay["slab_height_m"]), cul, rng)
                pid += 1

    if args.sim_backend == "gz" and fb.annotations:
        # ONE per model, not one per fruit. detach_supervisor.py needs the
        # knuckle ANGLES: the abscission joint is a passive spring, so the
        # bending moment it carries is k*theta, and theta is what the
        # simulator will tell you. Without this system nothing publishes
        # joint_state and the supervisor has nothing to threshold on -- it
        # would sit there watching an empty topic while the gripper pulls.
        u.raw_gazebo(
            '  <gazebo>\n'
            '    <plugin filename="ignition-gazebo-joint-state-publisher-system"\n'
            '            name="ignition::gazebo::systems::JointStatePublisher">\n'
            '    </plugin>\n'
            '  </gazebo>')

    return u, fb


def scene_header(u, fb, args):
    """The provenance comment at the top of every generated URDF."""
    # Computed here, not left for whoever writes the world file to guess.
    # A world whose max_step_size is too large does not fail loudly -- the
    # stiff joints buzz, the springs inject energy, and the scene either
    # shivers or explodes several seconds in, which reads as a modelling
    # problem rather than an integration one.
    cond = conditioning(u)
    if cond["worst"]:
        step_note = (
            "  TIMESTEP  (criterion omega*dt <= %.2f)\n"
            "    stiffest joint    : %s (%s)\n"
            "      k = %.4g   I_eff = %.4g   omega = %.0f rad/s   "
            "zeta = %.4g\n"
            "      omega*dt at 1 ms = %.1f;  bound = %.2e s (%.1f us)\n"
            % (cond["target"], cond["worst"], cond["worst_type"],
               cond["k"], cond["i_eff"], cond["omega"], cond["zeta"],
               cond["omega_dt_ref"], cond["dt_max"], cond["dt_max"] * 1e6))
        if cond.get("osc_worst") == cond["worst"]:
            step_note += (
                "    >> SET <max_step_size> %.2e s  (%.1f us) <<\n"
                "    This joint is underdamped (zeta < 1), so it really can "
                "ring\n"
                "    and the bound above is the one that matters.\n"
                % (cond["dt_max"], cond["dt_max"] * 1e6))
        elif cond.get("osc_worst"):
            step_note += (
                "    stiffest ringing  : %s   omega = %.0f   zeta = %.3g\n"
                "    >> SET <max_step_size> %.2e s  (%.1f us) <<\n"
                "    The overall stiffest joint is overdamped (zeta >> 1) and "
                "relaxes\n"
                "    rather than ringing, and its spring is emitted with\n"
                "    <implicitSpringDamper>, so omega*dt does not bind it. The\n"
                "    underdamped figure is the one to size a world file from.\n"
                % (cond["osc_worst"], cond["osc_omega"], cond["osc_zeta"],
                   cond["osc_dt_max"], cond["osc_dt_max"] * 1e6))
        else:
            step_note += ("    Every spring joint has zeta >= 1; none can "
                          "ring, so this bound is conservative.\n")
    else:
        step_note = "  TIMESTEP: no spring joints; any step size integrates.\n"

    if cond["dyn_mass_min"] <= 0.0:
        # A fully rigid scene (canopy_dof rigid at LOD <= 1) has no moving
        # body at all, so there is no ratio to condition. Say that, rather
        # than printing "0".
        mass_note = ("  MASS RATIO: n/a - no dynamic links; every joint in "
                     "this scene is fixed.\n")
    else:
        mass_note = ("  MASS RATIO: %.3g (dynamic links %.4g .. %.4g kg)%s\n"
                     % (cond["dyn_mass_ratio"], cond["dyn_mass_min"],
                        cond["dyn_mass_max"],
                        "   EXCEEDS 1e5 - see check_physics.py "
                        "--max-step-size"
                        if cond["dyn_mass_ratio"] > 1e5 else ""))

    hdr = ("GENERATED FILE. Do not hand-edit; regenerate instead.\n"
           "  generator : generate_plantation.py\n"
           "  data      : %s\n"
           "  cultivar  : %s   rows: %s   plants/row: %s   seed: %s\n"
           "  base LOD  : %s   deformable: %s fruit at LOD %s\n"
           "  canopy DOF: %s   sim backend: %s\n"
           "  links %d   joints %d   actuated DOF %d\n"
           "%s%s"
           "Spring stiffness is carried in <gazebo><springStiffness> tags,\n"
           "which are copied into the SDF joint on conversion. If your\n"
           "Gazebo build ignores them, run scripts/spring_effort_node.py.\n"
           % (os.path.basename(args.data), args.cultivar, args.rows,
              args.plants_per_row, args.seed, args.lod,
              args.deformable_count, args.deformable_lod, args.canopy_dof,
              args.sim_backend,
              len(u.links), len(u.joints), u.n_dof,
              step_note, mass_note))
    return hdr


def main():
    args = make_parser().parse_args()

    if args.sim_backend == "gz" and args.canopy_dof == "full":
        # MEASURED, and unresolved. A --canopy-dof full scene generated with
        # --sim-backend gz diverges in DART within a few thousand steps:
        #   dart/dynamics/RevoluteJoint.cpp:186 ... Assertion
        #   `math::verifyTransform(mT)' failed
        # The same scene generated WITHOUT --sim-backend gz is stable, and
        # bisecting the difference points at <preserveFixedJoint>, not at the
        # DetachableJoint plugins (stripping them does not help) and not at
        # any YAML value -- reverting the turgor multiplier, the knuckle
        # stiffness, the leaf contact stiffness and the mass floor each leaves
        # it diverging. Smaller timesteps do not help either: it fails at
        # 500 us, 100 us and 20 us alike.
        #
        # Not silently worked around, because the mechanism is not understood
        # well enough to claim a fix. Every other canopy mode is unaffected --
        # 'presented' is what the bench scene and the harvesting demo use, and
        # it is exercised end-to-end by test_detach_acceptance.py.
        sys.stderr.write(
            "WARNING: --canopy-dof full with --sim-backend gz produces a scene "
            "that diverges\n"
            "         in DART (RevoluteJoint verifyTransform assertion). The "
            "URDF is written\n"
            "         and is fine to inspect, but do not simulate it. Use "
            "--canopy-dof truss\n"
            "         or presented for detachable scenes. See D-31.\n")

    with open(args.data, "r") as fh:
        data = yaml.safe_load(fh)
    u, fb = build_scene(args, data)
    hdr = scene_header(u, fb, args)

    outp = os.path.abspath(args.out)
    d = os.path.dirname(outp)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(outp, "w") as fh:
        fh.write(u.dumps(hdr))

    ann_path = args.annotations
    if not ann_path:
        ann_path = os.path.splitext(outp)[0] + "_annotations.json"
    with open(ann_path, "w") as fh:
        json.dump(dict(model=args.name, fruit=fb.annotations), fh, indent=2)

    print("wrote %s" % outp)
    print("  links %d   joints %d   actuated DOF %d   fruit %d"
          % (len(u.links), len(u.joints), u.n_dof, len(fb.annotations)))
    print("wrote %s  (ground-truth labels)" % ann_path)


if __name__ == "__main__":
    main()
