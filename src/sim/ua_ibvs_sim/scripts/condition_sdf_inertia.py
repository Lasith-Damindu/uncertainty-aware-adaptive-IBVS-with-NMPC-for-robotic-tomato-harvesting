#!/usr/bin/env python3
"""Condition the SDF plantation's inertias during Fortress scene generation.

The numeric floors below are retained from the original measured conditioning
work. The historical ODE measurements explain their origin; this utility is
ROS-independent and is also used by the current Fortress generation pipeline.

    condition_sdf_inertia.py in.sdf -o out.sdf

WHY THIS IS NEEDED, AND WHY IT IS NOT IN THE GENERATOR

The plantation generator builds every compound canopy joint (the 2-DOF
peduncle, rachis and pedicel "universal" joints, and the abscission knuckle)
out of two revolute joints separated by a dummy link. Those dummy links are
placeholders carrying no real tissue, so the generator gives them a small
fraction of the segment mass and floors their inertia at MIN_INERTIA = 1e-9.
That is fine for a solver that scales. It is fatal for ODE, in TWO separate
ways that have to be fixed with two different numbers.

  ---- failure 1: mass ratio, fixed by --min-mass ----
The shipped plant hands Gazebo links of 1.3e-5 kg directly jointed into a
chain whose root is the 250 kg lumped base: a ratio of 1.9e7, far outside what
a quickstep LCP can condition. The constraint rows for the light links are
numerically negligible beside their neighbours, so the solver cannot enforce
them and the joints come apart.

MEASURED before this filter: the plant did not sag, it disintegrated. Truss
links ended up 0.4 m from the parents they were jointed to, every fruit
finished on the greenhouse floor at z ~ 0.02, and it was still moving 0.34 m
per 5 s after half a minute. That is easy to misread as "the springs were
dropped in conversion" - the failure the plantation package's README warns
about - and it is NOT that. The spring tags are all present and correct.

  ---- failure 2: spring frequency, fixed by --connector-min-inertia ----
Fixing the mass ratio alone is not enough, and the second failure only appears
once the truss is stiff enough to hold itself up. A canopy spring sits between
two of these dummy links, so the frequency the integrator has to resolve is
set by the DUMMY link's inertia, not by the truss the spring is really
swinging. At the shipped peduncle stiffness of 1.67 N m/rad against 1e-7
kg m^2, that is omega = 4082 rad/s: omega*dt = 4.1 at a 1 ms step, which no
explicit or semi-implicit integrator can hold. MEASURED: joint velocities of
+/-8 rad/s that never decayed - the truss ringing itself apart.

The cure is to give the connectors a rotational inertia commensurate with what
the joint is actually swinging. The real truss inertia about the peduncle
joint is 6.5e-3 kg m^2, so the 3e-4 floor used here is 4.6% of it -
dynamically irrelevant - while holding omega*dt at 0.17 even at the stiffest
truss support setting.

  ---- why this is applied BY LINK CLASS and not as one blanket floor ----
A blanket high floor would also hit the fruit cores, whose real inertia is
~5e-6 kg m^2. Inflating those twentyfold would change how a fruit rolls
between the gripper pads, which is precisely the behaviour this rig exists to
measure. So the high floor is applied ONLY to the virtual connector links,
identified by the generator's own naming:

    *_pax, *_ax, *_knuckle      compound-joint connectors  -> high floor
    *_nNN_aN                    fruit shell axis links     -> low floor only
                                (prismatic: mass sets their frequency, not
                                 inertia, so inflating inertia buys nothing
                                 and would only stiffen shell rotation)
    everything else             real tissue                -> low floor only

This lives in the Gazebo-Classic build step, not in the generator, because it
is a property of THIS solver rather than of the plant. The generator also
targets gz-sim, whose solver does not need it, and the URDF stays the single
source of truth.
"""
import argparse
import re
import sys


# Floors chosen against the lightest REAL bodies in the scene, not picked
# round. Fruit cores are 3.3e-2 kg and pedicel segments ~4e-3 kg, so 5e-4 kg
# keeps every connector at least 8x lighter than its lightest real neighbour
# while lifting the worst mass ratio from 1.9e7 to 5e5.
DEFAULT_MIN_MASS = 5.0e-4            # kg
DEFAULT_MIN_INERTIA = 1.0e-7         # kg m^2, everything
DEFAULT_CONNECTOR_MIN_INERTIA = 3.0e-4   # kg m^2, virtual connectors only

INERTIA_DIAG = ("ixx", "iyy", "izz")

# The generator's names for the massless links that make up a compound joint.
CONNECTOR_RE = re.compile(r"(_pax|_ax|_knuckle)$")
# Fruit shell axis links: prismatic chain, so mass - not inertia - sets their
# frequency. Must be tested BEFORE CONNECTOR_RE, since they also end in _aN.
SHELL_AXIS_RE = re.compile(r"_n\d+_a\d+$")


def classify(name):
    if SHELL_AXIS_RE.search(name):
        return "shell_axis"
    if CONNECTOR_RE.search(name):
        return "connector"
    return "real"


def condition(text, min_mass, min_inertia, connector_min_inertia):
    stats = dict(mass=0, inertia=0, connector_inertia=0)
    classes = dict(connector=0, shell_axis=0, real=0)

    def fix_link(m):
        name = re.match(r"<link name='([^']*)'>", m.group(1)).group(1)
        body = m.group(2)
        kind = classify(name)
        classes[kind] += 1
        floor = connector_min_inertia if kind == "connector" else min_inertia

        def fix_mass(mm):
            if float(mm.group(1)) < min_mass:
                stats["mass"] += 1
                return "<mass>%g</mass>" % min_mass
            return mm.group(0)

        body = re.sub(r"<mass>([^<]+)</mass>", fix_mass, body)

        for tag in INERTIA_DIAG:
            def fix_i(mm, tag=tag, floor=floor, kind=kind):
                if float(mm.group(1)) < floor:
                    stats["connector_inertia" if kind == "connector"
                          else "inertia"] += 1
                    return "<%s>%g</%s>" % (tag, floor, tag)
                return mm.group(0)
            body = re.sub(r"<%s>([^<]+)</%s>" % (tag, tag), fix_i, body)

        return m.group(1) + body + m.group(3)

    out = re.sub(r"(<link name='[^']*'>)(.*?)(</link>)", fix_link, text,
                 flags=re.S)
    return out, stats, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sdf")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--min-mass", type=float, default=DEFAULT_MIN_MASS)
    ap.add_argument("--min-inertia", type=float, default=DEFAULT_MIN_INERTIA)
    ap.add_argument("--connector-min-inertia", type=float,
                    default=DEFAULT_CONNECTOR_MIN_INERTIA)
    args = ap.parse_args()

    text = open(args.sdf).read()
    out, stats, classes = condition(text, args.min_mass, args.min_inertia,
                                    args.connector_min_inertia)

    with open(args.out, "w") as fh:
        fh.write(out)

    print("links: %d connector, %d shell axis, %d real"
          % (classes["connector"], classes["shell_axis"], classes["real"]))
    print("raised %d mass values to >= %g kg" % (stats["mass"], args.min_mass))
    print("raised %d inertia terms to >= %g kg m^2 (general)"
          % (stats["inertia"], args.min_inertia))
    print("raised %d inertia terms to >= %g kg m^2 (connectors)"
          % (stats["connector_inertia"], args.connector_min_inertia))

    masses = [float(v) for v in re.findall(r"<mass>([^<]+)</mass>", out)]
    if masses:
        print("mass range %.3e .. %.3e kg  (ratio %.2e)"
              % (min(masses), max(masses), max(masses) / min(masses)))
    if classes["connector"] == 0:
        print("WARNING: matched no connector links - has the generator's "
              "link naming changed? The stiff-spring fix did nothing.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
