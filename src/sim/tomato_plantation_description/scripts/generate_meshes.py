#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_meshes.py -- procedural tomato fruit geometry, one OBJ per cultivar.

Primitive spheres are fine for physics but useless for perception work: a
detector trained on billiard balls will not transfer to fruit. The visible
morphology that actually matters is

  * LOCULE RIBBING. Carpel walls pull the surface inward, producing one
    groove per locule. Beefsteak (7-9 locules) is visibly lobed; cherry
    (2 locules) is essentially round. Ribbing is strongest at the shoulder
    and fades toward the blossom end.
  * STEM-END DEPRESSION. A dimple where the pedicel attaches, under the calyx.
  * BLOSSOM SCAR. A small flat/dimple at the antipode.
  * POLAR RATIO. Oblate for beefsteak and salad types, elongated for plum
    and pear types.

Meshes are built at UNIT DIAMETER (radius 0.5 in every axis) so the URDF can
scale them by (2a, 2a, 2c) and get the sampled per-fruit size for free.

Output: meshes/fruit_<cultivar>.obj  with vertex normals.

Usage:
  ./generate_meshes.py --out ../meshes
  ./generate_meshes.py --out ../meshes --rings 64 --segments 96   # hi-res
"""

import argparse
import math
import os
import sys

try:
    import yaml
except ImportError:
    sys.exit("PyYAML required:  pip install pyyaml")


def profile(u, shape):
    """Horizontal radius multiplier as a function of u = z / (polar semi-axis),
    u in [-1, 1] with +1 at the stem end. Returns 1.0 for a plain ellipsoid."""
    if shape == "pear":
        # teardrop: pinched toward the stem end
        t = max(0.0, u)
        return 1.0 - 0.52 * (t ** 1.35)
    if shape == "ellipsoid":
        # plum: gently barrelled, slightly fuller below the equator
        return 1.0 + 0.05 * (1.0 - u * u) - 0.03 * u
    if shape in ("oblate", "ribbed"):
        # broad shoulders, tapering a little to the blossom end
        return 1.0 + 0.035 * (1.0 - u * u) - 0.02 * u
    return 1.0


def radial_scale(u, phi, locules, rib_depth):
    """Locule ribbing. Deepest at the shoulder, fading to the blossom end."""
    if rib_depth <= 0.0 or locules < 2:
        return 1.0
    shoulder = max(0.0, 0.5 + 0.5 * u) ** 0.6      # 1 at stem end, 0 at base
    equator = (1.0 - u * u) ** 0.25                # vanish at the poles
    return 1.0 - rib_depth * shoulder * equator * \
        (0.5 + 0.5 * math.cos(locules * phi))


def polar_shape(u):
    """Stem-end depression and blossom scar, applied along the polar axis."""
    dimple = 0.13 * math.exp(-((1.0 - u) / 0.26) ** 2)     # stem end
    scar = 0.045 * math.exp(-((1.0 + u) / 0.22) ** 2)      # blossom end
    return 1.0 - dimple - scar


def build(shape, locules, rib_depth, rings, segments):
    verts, norms, faces = [], [], []

    for i in range(rings + 1):
        v = i / float(rings)
        theta = v * math.pi                # 0 at stem end (+z)
        u = math.cos(theta)
        s = math.sin(theta)
        pf = profile(u, shape)
        ps = polar_shape(u)
        for k in range(segments):
            phi = 2.0 * math.pi * k / segments
            rs = radial_scale(u, phi, locules, rib_depth)
            r = 0.5 * s * pf * rs
            z = 0.5 * u * ps
            verts.append((r * math.cos(phi), r * math.sin(phi), z))

    # analytic-ish normals via central differences on the ring/segment grid
    def vid(i, k):
        return i * segments + (k % segments)

    for i in range(rings + 1):
        for k in range(segments):
            p = verts[vid(i, k)]
            a = verts[vid(min(i + 1, rings), k)]
            b = verts[vid(max(i - 1, 0), k)]
            c = verts[vid(i, k + 1)]
            d = verts[vid(i, k - 1)]
            t1 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
            t2 = (c[0] - d[0], c[1] - d[1], c[2] - d[2])
            n = (t2[1] * t1[2] - t2[2] * t1[1],
                 t2[2] * t1[0] - t2[0] * t1[2],
                 t2[0] * t1[1] - t2[1] * t1[0])
            ln = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
            if ln < 1e-12:
                n = (p[0], p[1], p[2])
                ln = max(1e-12, math.sqrt(sum(q * q for q in n)))
            norms.append((n[0] / ln, n[1] / ln, n[2] / ln))

    for i in range(rings):
        for k in range(segments):
            a = vid(i, k) + 1
            b = vid(i, k + 1) + 1
            c = vid(i + 1, k + 1) + 1
            d = vid(i + 1, k) + 1
            faces.append((a, b, c))
            faces.append((a, c, d))

    return verts, norms, faces


def write_obj(path, verts, norms, faces, header):
    with open(path, "w") as fh:
        fh.write("# %s\n" % header)
        for v in verts:
            fh.write("v %.6f %.6f %.6f\n" % v)
        for n in norms:
            fh.write("vn %.6f %.6f %.6f\n" % n)
        for f in faces:
            fh.write("f %d//%d %d//%d %d//%d\n"
                     % (f[0], f[0], f[1], f[1], f[2], f[2]))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",
                    default=os.path.join(here, "..", "config",
                                         "tomato_biophysics.yaml"))
    ap.add_argument("--out", default=os.path.join(here, "..", "meshes"))
    ap.add_argument("--rings", type=int, default=44)
    ap.add_argument("--segments", type=int, default=64)
    args = ap.parse_args()

    with open(args.data) as fh:
        data = yaml.safe_load(fh)
    if not os.path.isdir(args.out):
        os.makedirs(args.out)

    for key, cul in data["cultivars"].items():
        shape = cul["shape"]
        loc = cul.get("locules", 3)
        # Ribbing scales with locule count: 2-locule cherries are smooth,
        # 9-locule heirlooms are deeply lobed.
        rib = cul.get("rib_depth_fraction",
                      min(0.085, max(0.0, (loc - 2) * 0.011)))
        v, n, f = build(shape, loc, rib, args.rings, args.segments)
        p = os.path.join(args.out, "fruit_%s.obj" % key)
        write_obj(p, v, n, f,
                  "%s (%s) shape=%s locules=%d rib=%.3f unit-diameter"
                  % (cul["common_name"], cul["botanical"], shape, loc, rib))
        print("  %-22s %5d verts %5d faces  locules=%d rib=%.3f"
              % (os.path.basename(p), len(v), len(f), loc, rib))
    print("wrote %d meshes to %s" % (len(data["cultivars"]),
                                     os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
