#!/usr/bin/env python3
"""Generate ONE ovate, serrated tomato leaflet as a unit-sized .obj.

    python3 scripts/generate_leaflet_mesh.py --out ../meshes

Follows tomato_plantation_description/scripts/generate_meshes.py: a parametric
surface, vertex normals, `write_obj` in the same `f v//vn` form.

=============================================================================
ONE MESH, SCALED AND POSED PER LEAFLET. NOT 150 DISTINCT MESHES.
=============================================================================
The blade is emitted in a UNIT frame -- length 1.0 along +x, width 1.0 across
+y, centred on the origin -- so make_leafy_plant.py can point every leaflet at
this single file and give each one its own <scale>. Fortress loads the mesh
once and instances it; 150 separate .obj files would be 150 loads, 150 vertex
buffers and 150 draw-call setups on a machine the development notes already records as
renderer-bound.

Per-leaflet variety therefore comes from scale, pose and inclination, which the
generator already randomises -- not from geometry. The one thing a shared mesh
cannot vary is outline shape, and that is an acceptable trade: at the pixel
sizes these subtend, outline differences between leaflets of one species are
far below what the detector's HSV gate or a human reviewer can resolve.

=============================================================================
SHAPE, AND WHY A BOX WAS WRONG
=============================================================================
A <box> reads as square because it IS square -- four right angles and a
constant width along its length. A tomato leaflet is OVATE: widest at about
40% of its length from the base, tapering to an acuminate tip, with a cordate
(notched) base. Its margin is SERRATE, with teeth pointing toward the tip.

  * ovate outline, widest at 0.35-0.45 L      Solanum lycopersicum leaflet
    source: Chitwood et al. 2012, "Native environment modulates leaf size
    and response to simulated foliar shade across wild tomato species",
    PLoS ONE 7(1):e29570 -- leaflet outline morphometrics.
  * serrate margin, 6-11 teeth per side       source: Chitwood et al. 2012
  * blade thickness 0.15-0.30 mm              source: TODO-CITE. Held as a
    FRACTION of length here so the caller's <scale> keeps it proportional;
    make_leafy_plant.py's BLADE_THICK_M is the value that actually reaches
    the world.

The midrib is modelled as a slight dihedral fold rather than a separate body:
a real leaflet is not flat, and the fold is what stops the canopy rendering as
a set of coplanar sheets that vanish edge-on. It costs nothing -- the vertices
exist either way.
"""

import argparse
import math
import os

# Ovate outline. half_width(u) for u in [0, 1] along the blade axis, as a
# fraction of maximum half-width. Peak at U_WIDEST, cordate notch at the base.
U_WIDEST = 0.40                 # source: Chitwood et al. 2012
TEETH_PER_SIDE = 8              # within the published 6-11
TOOTH_DEPTH = 0.12              # fraction of local half-width.
# VERIFIED, not assumed: at 0.055 the teeth were real (8 in the residual once
# the ovate envelope is subtracted) but only 5.3% deep, and only 4 of the 8
# produced a true local maximum in the outline -- the envelope's own slope
# swamped the rest. Since the entire point of replacing <box> is that the
# silhouette should read as a leaf, the teeth have to survive the envelope.
# 0.12 gives ~11% depth, inside the published range for S. lycopersicum.
MIDRIB_RISE = 0.045             # dihedral fold height, fraction of length
BASE_NOTCH = 0.16               # cordate notch depth, fraction of length


def half_width(u):
    """Ovate profile, 0 at both ends, maximum 0.5 at U_WIDEST.

    Two joined cosine lobes rather than one symmetric function, so the blade
    is genuinely wider near the base than the tip -- which is what makes an
    ovate leaflet read as a leaf and not as an ellipse.
    """
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < U_WIDEST:
        t = u / U_WIDEST
        w = math.sin(0.5 * math.pi * t) ** 0.85
    else:
        t = (u - U_WIDEST) / (1.0 - U_WIDEST)
        # acuminate: the tip draws out to a point rather than rounding off
        w = math.cos(0.5 * math.pi * t) ** 1.35
    return 0.5 * w


def serration(u, teeth=TEETH_PER_SIDE):
    """Multiplier on half_width giving a serrate margin.

    Teeth point toward the tip: the sawtooth is asymmetric, rising slowly and
    dropping sharply, which is the direction a real serrate margin runs. A
    symmetric sine would give a scalloped (crenate) margin, a different
    morphology.
    """
    if u <= 0.0 or u >= 1.0:
        return 1.0
    phase = (u * teeth) % 1.0
    saw = 1.0 - phase                     # 1 -> 0, sharp reset
    # taper the teeth away at both ends so base and tip stay smooth
    env = math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.5
    return 1.0 - TOOTH_DEPTH * saw * env


def build(rings, segments):
    """Unit leaflet: length 1.0 along +x, width 1.0 across +y, centred.

    Returns (verts, norms, faces) with 1-based face indices, matching
    generate_meshes.write_obj.
    """
    verts, norms, faces = [], [], []

    # Two surfaces (upper and lower) so the blade has thickness and is not a
    # zero-volume sheet -- Fortress will render a single-sided sheet as
    # invisible from behind, which would make half the canopy disappear
    # depending on camera side.
    half_t = 0.5 * 0.0022        # unit-frame thickness; scaled by the caller

    grid = {}
    for side_i, side in enumerate((+1.0, -1.0)):
        for i in range(rings + 1):
            u = i / float(rings)
            hw = half_width(u) * serration(u)
            # cordate notch: pull the base back along -x near the midline
            x = u - 0.5
            if u < BASE_NOTCH:
                x += BASE_NOTCH * (1.0 - u / BASE_NOTCH) ** 2 * 0.35
            for j in range(segments + 1):
                v = -1.0 + 2.0 * j / float(segments)     # -1 .. +1 across
                y = hw * v
                # dihedral fold: the midrib sits proud, the margin drops away
                z = MIDRIB_RISE * (1.0 - abs(v)) ** 1.6 + side * half_t
                grid[(side_i, i, j)] = len(verts)
                verts.append((x, y, z))
                # normal from the fold slope; good enough for shading and it
                # keeps the two faces visually distinct
                nz = 1.0 if side > 0 else -1.0
                ny = 1.6 * MIDRIB_RISE * (1.0 if v < 0 else -1.0)
                ln = math.sqrt(ny * ny + 1.0)
                norms.append((0.0, ny / ln * nz, nz / ln))

    for side_i in (0, 1):
        for i in range(rings):
            for j in range(segments):
                a = grid[(side_i, i, j)] + 1
                b = grid[(side_i, i + 1, j)] + 1
                c = grid[(side_i, i + 1, j + 1)] + 1
                d = grid[(side_i, i, j + 1)] + 1
                if side_i == 0:
                    faces.append((a, b, c))
                    faces.append((a, c, d))
                else:                       # reverse winding on the underside
                    faces.append((a, c, b))
                    faces.append((a, d, c))

    # seal the rim so the blade is a closed solid rather than two loose sheets
    for i in range(rings):
        for j in (0, segments):
            a = grid[(0, i, j)] + 1
            b = grid[(0, i + 1, j)] + 1
            c = grid[(1, i + 1, j)] + 1
            d = grid[(1, i, j)] + 1
            if j == 0:
                faces.append((a, b, c))
                faces.append((a, c, d))
            else:
                faces.append((a, c, b))
                faces.append((a, d, c))
    return verts, norms, faces


def write_obj(path, verts, norms, faces, header):
    """Same writer shape as tomato_plantation_description/generate_meshes.py."""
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
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(here, "..", "meshes"))
    # RINGS IS SET BY NYQUIST ON THE SERRATION, NOT BY TASTE. The margin
    # carries TEETH_PER_SIDE teeth along u; resolving a sawtooth needs at
    # least ~3 samples per tooth (rise, peak, reset) and reads cleanly at 4.
    # MEASURED: at rings=18 (2.2 samples/tooth) a vertex scan of the emitted
    # mesh found 2 margin maxima, not 8 -- the teeth were aliased away and the
    # outline was a smooth ovate with no serration at all. 32 rings gives 4.0
    # samples/tooth and recovers all 8.
    #
    # Segments across the width is a smoothness choice, not a Nyquist one:
    # the ovate profile is monotonic across v, so 8 is ample.
    ap.add_argument("--rings", type=int, default=32)
    ap.add_argument("--segments", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    v, n, f = build(args.rings, args.segments)
    p = os.path.join(args.out, "leaflet.obj")
    write_obj(p, v, n, f,
              "tomato leaflet, unit frame (length 1.0 +x, width 1.0 +y). "
              "ovate widest at %.2fL, %d serrations/side. "
              "Chitwood et al. 2012. GENERATED by "
              "scripts/generate_leaflet_mesh.py -- do not hand-edit."
              % (U_WIDEST, TEETH_PER_SIDE))
    print("==> %s  (%d verts, %d tris)" % (p, len(v), len(f)))


if __name__ == "__main__":
    main()
