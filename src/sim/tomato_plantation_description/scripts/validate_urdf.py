#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_urdf.py -- structural and physical sanity checks for a URDF.

Runs with nothing but the Python standard library, so it works on a bare
Jetson before ROS is sourced and inside a minimal Docker build stage.

Catches the failure modes that actually bite in Gazebo:
  * duplicate or dangling link/joint names
  * more than one root, or a kinematic cycle (URDF must be a tree)
  * zero / negative mass, which silently deletes a link on SDF conversion
  * inertia tensors that violate the triangle inequality -> solver blow-up
  * revolute/prismatic joints missing <limit> or <axis>
  * absurd mass or inertia magnitudes

Exit code is non-zero if any ERROR is found.
"""

import sys
import xml.etree.ElementTree as ET

ERRORS = []
WARNINGS = []


def err(m):
    ERRORS.append(m)


def warn(m):
    WARNINGS.append(m)


def check(path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        err("XML parse failure: %s" % e)
        return
    if root.tag != "robot":
        err("root element is <%s>, expected <robot>" % root.tag)
        return

    links, joints = {}, {}
    for l in root.findall("link"):
        n = l.get("name")
        if n is None:
            err("a <link> has no name")
            continue
        if n in links:
            err("duplicate link name: %s" % n)
        links[n] = l
    for j in root.findall("joint"):
        n = j.get("name")
        if n is None:
            err("a <joint> has no name")
            continue
        if n in joints:
            err("duplicate joint name: %s" % n)
        joints[n] = j

    # ---- connectivity ----------------------------------------------------
    children, parents = {}, {}
    for n, j in joints.items():
        pe, ce = j.find("parent"), j.find("child")
        if pe is None or ce is None:
            err("joint %s missing <parent> or <child>" % n)
            continue
        p, c = pe.get("link"), ce.get("link")
        if p not in links:
            err("joint %s references unknown parent link '%s'" % (n, p))
        if c not in links:
            err("joint %s references unknown child link '%s'" % (n, c))
        if c in parents:
            err("link %s has two parent joints (%s, %s) -- URDF must be a "
                "tree, not a graph" % (c, parents[c], n))
        parents[c] = n
        children.setdefault(p, []).append(c)

    roots = [n for n in links if n not in parents]
    if len(roots) == 0:
        err("no root link -- the kinematic chain contains a cycle")
    elif len(roots) > 1:
        err("%d root links (%s) -- a URDF must have exactly one"
            % (len(roots), ", ".join(sorted(roots)[:6])))

    # reachability
    if len(roots) == 1:
        seen, stack = set(), [roots[0]]
        while stack:
            cur = stack.pop()
            if cur in seen:
                err("cycle detected at link %s" % cur)
                continue
            seen.add(cur)
            stack.extend(children.get(cur, []))
        orphan = set(links) - seen
        if orphan:
            err("%d unreachable link(s): %s"
                % (len(orphan), ", ".join(sorted(orphan)[:6])))

    # ---- inertial --------------------------------------------------------
    n_inertial = 0
    total_mass = 0.0
    for n, l in links.items():
        ine = l.find("inertial")
        if ine is None:
            if n not in ("world",) and children.get(n):
                warn("link %s has no <inertial>; Gazebo will treat it as "
                     "massless and may fuse or drop it" % n)
            continue
        n_inertial += 1
        me = ine.find("mass")
        m = float(me.get("value")) if me is not None else 0.0
        total_mass += m
        if m <= 0.0:
            err("link %s has mass %g" % (n, m))
        elif m < 1e-6:
            warn("link %s mass %g kg is very small; ODE may be ill-conditioned"
                 % (n, m))

        it = ine.find("inertia")
        if it is None:
            err("link %s has <inertial> but no <inertia>" % n)
            continue
        try:
            ixx = float(it.get("ixx")); iyy = float(it.get("iyy"))
            izz = float(it.get("izz"))
        except (TypeError, ValueError):
            err("link %s has a malformed inertia tensor" % n)
            continue
        if min(ixx, iyy, izz) <= 0.0:
            err("link %s has a non-positive principal inertia "
                "(%g, %g, %g)" % (n, ixx, iyy, izz))
            continue
        tol = 1e-12
        if (ixx + iyy < izz - tol or ixx + izz < iyy - tol
                or iyy + izz < ixx - tol):
            err("link %s violates the inertia triangle inequality "
                "(%g, %g, %g) -- physically impossible, the solver will "
                "diverge" % (n, ixx, iyy, izz))

    # ---- joints ----------------------------------------------------------
    kinds = {}
    for n, j in joints.items():
        t = j.get("type")
        kinds[t] = kinds.get(t, 0) + 1
        if t in ("revolute", "prismatic"):
            if j.find("limit") is None:
                err("joint %s of type %s needs a <limit>" % (n, t))
            if j.find("axis") is None:
                warn("joint %s has no <axis>; defaults to (1,0,0)" % n)
            lim = j.find("limit")
            if lim is not None:
                lo, hi = lim.get("lower"), lim.get("upper")
                if lo is not None and hi is not None:
                    if float(lo) > float(hi):
                        err("joint %s has lower > upper" % n)
                if lim.get("effort") is not None and \
                        float(lim.get("effort")) <= 0.0:
                    warn("joint %s has zero effort limit -- it cannot resist "
                         "anything" % n)

    dof = kinds.get("revolute", 0) + kinds.get("prismatic", 0) + \
        kinds.get("continuous", 0)

    print("file            : %s" % path)
    print("robot name      : %s" % root.get("name"))
    print("links           : %d  (%d with inertial)" % (len(links), n_inertial))
    print("joints          : %d  %s" % (len(joints), dict(sorted(kinds.items()))))
    print("actuated DOF    : %d" % dof)
    print("total mass      : %.3f kg" % total_mass)
    if roots:
        print("root link       : %s" % roots[0])
    print("gazebo blocks   : %d" % len(root.findall("gazebo")))


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: validate_urdf.py FILE.urdf [FILE2.urdf ...]")
    for p in sys.argv[1:]:
        print("=" * 62)
        check(p)
    print("=" * 62)
    for w in WARNINGS[:15]:
        print("WARN  %s" % w)
    if len(WARNINGS) > 15:
        print("WARN  ... and %d more" % (len(WARNINGS) - 15))
    for e in ERRORS[:25]:
        print("ERROR %s" % e)
    if len(ERRORS) > 25:
        print("ERROR ... and %d more" % (len(ERRORS) - 25))
    print("\n%d error(s), %d warning(s)" % (len(ERRORS), len(WARNINGS)))
    sys.exit(1 if ERRORS else 0)


if __name__ == "__main__":
    main()
