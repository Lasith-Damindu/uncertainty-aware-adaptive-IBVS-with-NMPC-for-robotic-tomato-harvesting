#!/usr/bin/env python3
"""Graft literature-grounded compound foliage onto models/tomato_plant/model.sdf.

Run it, do not hand-edit the foliage. The block between the two FOLIAGE
markers in model.sdf is generated and will be overwritten:

    python3 scripts/make_leafy_plant.py --seed 0

WHY THIS EDITS IN PLACE INSTEAD OF EMITTING A WHOLE MODEL. tomato_plant's
stem / fruit / pedicel / wind block carries load-bearing documentation - the
pedicel's natural frequency derivation, and the whole record of why no
ApplyLinkWrench plugin lives in the model any more. Regenerating the file
wholesale would have to reproduce all of it, and would lose it the first time
someone changed the generator. So the generator owns exactly one delimited
region and nothing else.

=============================================================================
THE FOLIAGE IS VISUALS ON THE EXISTING `stem` LINK. NO NEW LINKS, NO NEW
JOINTS, NO NEW COLLISIONS.
=============================================================================
Three independent reasons, and the RTF one is not the strongest:

1. IT IS WHAT THE FOLIAGE IS FOR. The upgrade spec is explicit that attached
   foliage supplies STATIC clutter while `occluder_leaf` supplies CONTROLLED
   DYNAMIC occlusion, and that the two mechanisms must not be merged. Static
   clutter does not need to be a dynamic body.

2. COLLISION WOULD BE WRONG, NOT JUST EXPENSIVE. A real tomato leaf deflects
   out of the way of a gripper at a force far below anything this arm's 2.0 N
   wrist can notice. Modelling leaflets as rigid collidable boxes would make
   the foliage HARDER than the plant it represents, and would fail grasps for
   a reason with no physical counterpart. Phase 4's clearance constraint is
   specified against the pots, the distractors and the occluder - not leaves.

3. DART at `max_step_size 0.002` would have to broad-phase every leaflet on
   every one of 500 steps a second. At the counts below that is 120-170 extra
   collision bodies across the three plants in ibvs_bench.world, on a Jetson
   that the development notes already records as renderer-bound.

The cost that remains is rendering, which is the cost we actually want: the
leaves have to be in the image to occlude anything.

=============================================================================
SCALE: INTERNODES ARE TRUE SCALE, LEAF LENGTH IS NOT. THIS IS DELIBERATE.
=============================================================================
`tomato_plant` is a 0.34 m bench proxy, not a scale model of a 1.5-2.0 m
fruiting plant. Handling that by scaling everything uniformly would be worse
than handling it explicitly, so:

  * ANGLES AND COUNTS ARE SCALE-INVARIANT AND ARE USED AS PUBLISHED -
    phyllotactic divergence, leaflet counts, pinnate arrangement, petiole
    elevation, leaflet inclination. These are the morphology.
  * INTERNODE SPACING IS TRUE SCALE (0.05-0.08 m). It fits: one sympodial
    unit of an indeterminate tomato is three leaves and an inflorescence,
    which at a true-scale internode is ~0.21 m of stem, against the 0.34 m
    this model has. So the proxy is read as ONE SYMPODIAL UNIT carrying one
    truss, which is also why it carries exactly one fruit.
  * LEAF LENGTH IS REDUCED, 0.10-0.16 m against a published 0.25-0.50 m, and
    that is a deviation with a reason. The three plants in ibvs_bench.world
    stand 0.17 m apart. A true-scale 0.40 m compound leaf would span all
    three, interpenetrate its neighbours, and fill the frame - destroying the
    scene's purpose as a THREE-TARGET data-association benchmark and taking
    fruit-pixel occlusion straight to 100%, which is not a harder benchmark
    but a broken one. Leaf length is therefore set comparable to the plant
    spacing. Recorded in docs/crop_model_refs.md under "Deviations".

Every figure below carries its source. See docs/crop_model_refs.md for the
full reference list. Unattributed values are marked source: TODO-CITE per
the development notes' config convention.
"""

import argparse
import math
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _model(name):
    return os.path.normpath(os.path.join(HERE, "..", "models", name))


# ---------------------------------------------------------------------------
# TARGETS. Two plants in this package carry foliage, and they are NOT the same
# plant at two scales -- they are different models with different link
# topology, so the geometry each one needs is declared here rather than
# assumed.
#
#   bench  models/tomato_plant   a 0.34 m proxy, ONE `stem` link, loaded three
#                                times by worlds/ibvs_bench.world (scene:=bench)
#   bio    models/single_plant   the 127-link biological scaffold loaded by
#                                worlds/harvest_bench.world (scene:=bio), which
#                                is what `pick_place.launch.py` runs by default
#
# The bio plant has NO link called `stem`: its 16 internodes are lumped by the
# URDF->SDF conversion into `plantation_base`, which is the link welded to the
# world. Foliage therefore rides on `plantation_base` there, which is the same
# relationship the bench plant's `stem` has -- a world-fixed link that already
# carries the trunk geometry.
#
# stem_r / stem_base_z / stem_top_z / link_origin_z are MEASURED off each model
# rather than guessed; see the generator's --audit output.
TARGETS = {
    "bench": dict(
        name="bench",
        model=_model("tomato_plant"),
        model_uri="tomato_plant",
        attach_link="stem",
        # the stem link's own origin sits at its midpoint, z=0.170
        link_origin_z=0.170,
        stem_r=0.008,
        stem_base_z=0.0,
        stem_top_z=0.340,
        # REDUCED, and the header explains why: three plants stand 0.17 m
        # apart, so a true-scale 0.40 m leaf would span all three.
        leaf_len_m=(0.10, 0.16),
        leaf_count=(3, 5),
    ),
    "bio": dict(
        name="bio",
        model=_model("single_plant"),
        model_uri="single_plant",
        attach_link="plantation_base",
        # plantation_base's origin IS the model origin; the lumped internode
        # collisions are already expressed in that frame, so no offset.
        link_origin_z=0.0,
        # MEASURED off the lumped internode cylinders, D-38 plant (i00..i29):
        #   z 0.5000 .. 2.6948, radius tapering 0.00625 -> 0.00400
        # (was i00..i15, z 0.5000 .. 1.6751, before the plant grew from 3
        # trusses to the cultivar's own 8.)
        stem_r=0.0051,
        stem_base_z=0.500,
        # NOT 2.695, AND THE DIFFERENCE IS LOAD-BEARING. Leaves are laid DOWN
        # from stem_top_z one internode at a time (see _emit below), so
        # stem_top_z is not "how tall the plant is" -- it is "where the
        # foliage starts". Setting it to the true stem top would put every
        # leaf between z 2.11 and 2.69, which is 1.1 m above the highest fruit
        # the camera sees and 1.6 m above anything the arm can reach: foliage
        # that costs render time and occludes nothing.
        #
        # 1.60 is the top of the region that is actually in frame. The camera
        # sits on the arm near z 1.0-1.1 with a 54.4 deg vertical FOV, so at
        # its 0.4 m working range it sees roughly z 0.8 .. 1.3; trusses t00-t02
        # span z 0.893 .. 1.522 and carry 27 of the 56 fruit. Foliage from
        # 1.595 downward covers that band and the approach corridor beneath it.
        stem_top_z=1.600,
        # LONGER THAN THE BENCH, SHORTER THAN PUBLISHED, and both halves of
        # that are deliberate. Published S. lycopersicum compound leaf length
        # is 0.25-0.50 m (docs/crop_model_refs.md). The bench's 0.10-0.16 m
        # deviation exists because three plants stand 0.17 m apart -- there is
        # only ONE plant in the bio scene, so that reason does not apply and
        # the leaves can grow toward true scale.
        #
        # They are still held at the LOW end of published rather than the
        # middle, because leaf length sets fruit-pixel occlusion directly: the
        # fruit here are 10.8-23.0 mm and hang on trusses at z 1.07-1.57, i.e.
        # inside the leafy part of the stem. A 0.40 m leaf at a 0.055 m stem
        # radius reaches 0.45 m from the axis and would bury every truss.
        # source: DEVIATION, occlusion budget of this scene. Measured
        # fruit-pixel occlusion is reported with the Phase 2 result.
        leaf_len_m=(0.18, 0.26),
        # One leaf per internode is the real morphology -- 30 internodes, so
        # 30 leaves and ~234 leaflets, which is within a few percent of the
        # reference model's 240. It is NOT affordable here, and the number
        # below is set by measurement rather than by the reference.
        #
        # MEASURED, and this is the only data point that exists: at (8, 11) --
        # 11 leaves, 73 leaflets -- the paired RTF was 0.1140 -> 0.0875, i.e.
        # -23.2%. Linearly that is 0.318% per leaflet, so the -15% budget is
        # exhausted at ~47 leaflets and the reference's 240 would project to
        # RTF 0.027.
        #
        # RAISED from (4, 6) to (10, 12) by D-38, knowingly and against that
        # budget, for one reason that is itself measured: the plant is now
        # 2.69 m of stem instead of 1.18 m, and the foliage band is capped at
        # z 1.60 (see stem_top_z), so a larger share of each leaf sits outside
        # the camera frustum and is culled. Whether that offsets the extra
        # leaflets is EXACTLY what Phase 3 measures. It is a projection until
        # then, and the projection is that this FAILS the -15% budget at
        # roughly -27%.
        #
        # If it does fail, the fix is NOT to trim this number blindly: the
        # cost may be draw calls or fill rate rather than vertices, and those
        # want different remedies. One paired run at fixed leaflet count with
        # leaflet.obj decimated from 594 to ~150 vertices separates them.
        # Do not raise this without re-measuring; do not lower it without
        # first finding out which cost you are paying.
        # SET BY THE DE-LEAFING LITERATURE, not by the render budget, and
        # RAISED from (10, 12) by D-44.
        #
        # 10-12 is what Raya et al. 2024 call INTENSE leaf removal (LRI), and
        # they measure it costing 15% of dry biomass and 17% of yield against
        # their control -- i.e. it is the over-pruned end, not normal practice.
        # Kim et al. 2014's "Leaf-14" rule keeps 14 leaves from the growing tip;
        # Raya's control keeps roughly 35-47% more leaves than LRI, i.e. 14-17.
        # 14-16 is therefore the properly supported functional leaf number and
        # 11 was the intensively pruned low end.
        #   source: [16] Raya et al. 2024, Horticulturae; [19] Kim et al.
        #           2014, Hortic Environ Biotechnol. Numbering is
        #           docs/crop_model_refs.md's; see its section 7a.
        #
        # IT ALSO HAS TO BE THIS HIGH TO COVER THE BAND. At 11 leaves over the
        # 1.68 m de-leafed band the node pitch is 0.152 m, so a fruit can fall
        # in a gap between two leaves: MEASURED, one of sixteen did (p00_t02_f01
        # at z 1.3247, 4 leaf vertices within +/-0.05 m). Coverage at this band
        # length is geometrically impossible below ~17 nodes of pitch, so the
        # count is not being inflated to chase the metric -- the metric and the
        # literature happen to agree. The render cost is NOT stated here: this
        # machine cannot produce a trustworthy RTF number (the development notes, absent
        # jetson_clocks, measured 40% run-to-run spread).
        leaf_count=(14, 16),
    ),
}

BEGIN = "<!-- FOLIAGE-BEGIN: generated by scripts/make_leafy_plant.py -->"
END = "<!-- FOLIAGE-END -->"

# ---------------------------------------------------------------------------
# MORPHOLOGY. Every entry is (value, source).
# ---------------------------------------------------------------------------
# Divergence angle between successive leaves. 137.5 deg is the golden angle of
# spiral phyllotaxis (Kuhlemeier 2017). Measured directly in tomato by
# Kanahama et al. 1993, who report a mean of 135.3 deg and note their +/-2.5
# deg accuracy is equally compatible with 137.5. We use 137.5 and jitter by
# the spread they measured.
#   source: Kuhlemeier 2017, Curr Biol; Kanahama et al. 1993, J Jpn Soc Hort Sci
PHYLLOTAXY_DEG = 137.5
PHYLLOTAXY_JITTER_DEG = 6.0     # Kanahama's leaf-to-leaf spread, 120.3..141.3

# Leaflets per compound leaf. Tomato leaves are imparipinnate: opposite
# lateral pairs plus one terminal leaflet, so the count is odd. Leaflet number
# is the trait that defines leaf complexity and varies strongly with rank and
# genotype (Koch et al. 2018; Chitwood et al. 2013; Zhu et al. 2023).
#   source: Koch et al. 2018, Ann Bot (leaf/leaflet area by rank in S. lycopersicum)
LATERAL_PAIRS = (2, 4)          # -> 5, 7 or 9 leaflets including the terminal

# Internode spacing, metres. TRUE SCALE - see the header.
#   source: van der Meer et al. 2023, Front Plant Sci (internode length measured
#           with interplant variation in FRUITING glasshouse tomato)
INTERNODE_M = (0.050, 0.080)

# Compound leaf length is PER TARGET -- see TARGETS above. Published length
# for fruiting greenhouse tomato is 0.25-0.50 m; both targets deviate from it
# downward, for different and separately stated reasons.

# Petiole elevation from horizontal, degrees. Negative droops.
#
# THIS IS RANK-DEPENDENT, NOT ONE RANGE, and that matters twice over.
#
# Botanically: leaf angle is the single architectural trait with the largest
# effect on canopy light interception - Chen et al. 2014 put shoot dry mass
# sensitivity to it at up to 20% - and Sarlikioti et al. 2011 found that
# EXPLICITLY DESCRIBED leaf angles change simulated interception in the middle
# of the canopy even at identical total interception, i.e. a single fixed or
# ellipsoidal angle is not good enough. Young upper leaves are markedly more
# erect than mature lower ones, which droop.
#
# Geometrically, for THIS model: the stem ends at z = 0.340 and the fruit
# hangs at z = 0.380, ABOVE it. A uniformly drooping canopy therefore sits
# entirely below the target and occludes exactly nothing - which is what the
# first generated version did. The erect upper leaves are what bring foliage
# up around the fruit, so this gradient is load-bearing for Phase 5's whole
# purpose, not decoration.
#   source: Sarlikioti et al. 2011, Ann Bot; Chen et al. 2014, J Exp Bot;
#           van der Meer et al. 2023, Front Plant Sci (petiole angle, measured
#           interplant variation in fruiting glasshouse tomato)
PETIOLE_ELEV_TOP_DEG = (15.0, 40.0)     # rank 0-1: young, erect
PETIOLE_ELEV_BASE_DEG = (-25.0, 5.0)    # older leaves below, drooping

# Leaflet inclination about the rachis, degrees. Modelled as a spread about
# the leaf plane rather than a single value: an explicitly described
# distribution changes simulated interception even at equal total leaf area
# (Sarlikioti et al. 2011).
#   source: Sarlikioti et al. 2011, Ann Bot; Ponce de Leon et al. 2019 Ecol Modell
LEAFLET_INCL_DEG = (-35.0, 35.0)

# Leaflet blade proportions, as fractions of the compound leaf length.
# Terminal leaflet is the largest; laterals grow toward the tip.
#   source: Koch et al. 2018, Ann Bot (leaflet area increases with rank along
#           the rachis); Sotelo-Cardona et al. 2021 (terminal leaflet size)
LEAFLET_LEN_FRAC = (0.26, 0.36)
LEAFLET_ASPECT = (1.5, 2.2)     # length : width
TERMINAL_BONUS = 1.25           # terminal leaflet is larger than the laterals
# BLADE_THICK_M IS GONE. It sized a <box>; the blade is now a mesh whose
# thickness is carried in the unit mesh and scaled with the leaflet's length
# (see _blade). A separate thickness constant here would be a second source of
# truth for the same dimension.

# How many leaves the visible stem carries is PER TARGET -- see TARGETS. The
# morphology behind it is shared: one sympodial unit is 3 leaves + 1
# inflorescence, and each stem is long enough for some number of those.
#   source: sympodial structure, Korol 2022, Vegetable crops of Russia

# Colour. Adaxial (upper) surfaces are darker than abaxial (lower).
# MUST BE INLINE: Fortress does NOT load Ogre .material scripts and renders a
# <script><uri> near-white with no warning (the development notes). That would move the
# HSV gate tomato_detector is tuned against.
LEAF_RGB = (0.13, 0.34, 0.10)
RACHIS_RGB = (0.18, 0.36, 0.13)

# Stem geometry is PER TARGET -- see TARGETS, where each entry records the
# numbers measured off the model it grafts onto.


# ---------------------------------------------------------------------------
# WHERE THE CANOPY SITS ON THE STEM. This is horticulture, not taste.
# ---------------------------------------------------------------------------
# An indeterminate high-wire tomato is DE-LEAFED FROM BELOW. Leaves under the
# truss being harvested are stripped, so the canopy occupies the UPPER stem and
# the ripe fruit hang at or just below its lower edge. Basal defoliation is
# standard commercial practice because light entering a high-wire house is
# mostly intercepted at the top of the canopy while lower leaves age into sinks
# (Appolloni et al. 2023); Kim and Kubota 2025 state the commercial rule
# directly as "no leaves below harvesting trusses", and Heuvelink et al. 2005
# model the standard case as removing a vegetative unit's leaves one week
# before the truss above it is harvest ripe.
#
# HOW FAR DOWN THE LEAVES SURVIVE spans a small, sourced range:
#   Raya et al. 2024 control  leaves kept down to TWO leaves BELOW the truss
#                             close to harvest  -> the most conservative rule
#   Kim et al. 2014 "Start-H" leaves kept down to ONE leaf ABOVE the truss
#                             where harvesting begins -> the most severe
# We take Raya's control, i.e. LEAVES_BELOW_HARVEST_TRUSS = 2. It is the
# retained end of the published range, and it is the only one of the two that
# still puts foliage at the height of the harvest truss's own fruit, which hang
# BELOW their rachis. Start-H would strand them in clear air.
#   source: [15] Kim and Kubota 2025, Front Plant Sci; [16] Raya et al. 2024,
#           Horticulturae; [17] Appolloni et al. 2023, Agronomy; [18] Heuvelink
#           et al. 2005; [19] Kim et al. 2014, Hortic Environ Biotechnol.
#           Numbering is docs/crop_model_refs.md's; see its section 7.
LEAVES_BELOW_HARVEST_TRUSS = 2

# WHAT THIS REPLACED, AND WHY IT WAS WRONG. `bio` used to declare
# stem_top_z = 1.600 and lay 11 leaves DOWNWARD from it at one true internode
# each, so the canopy occupied z 0.783 .. 1.716 of a 0.500 .. 2.636 m stem --
# all foliage in the bottom half, bare above. MEASURED on that plant: 5 of 16
# fruit had NO leaf vertex within +/-0.05 m of their height, the nearest leaf to
# them was 188 .. 748 mm away, and the ripest fruit (truss t00, the harvest
# truss) sat in the DENSEST foliage. That is the de-leafing rule inverted. See
# D-44.
#
# THE LEAF BUDGET CANNOT COVER THE BAND AT TRUE SPACING, so the model DECIMATES
# the phyllotactic sequence instead of TRUNCATING it. One leaf per internode
# over the band would be ~24 leaves and ~160 leaflets, against a leaflet count
# this machine is already at the edge of (crop_model_refs section 6). Keeping
# every k-th leaf preserves the canopy's vertical extent and the shape of its
# leaf-area profile; keeping the first n and dropping the rest destroys both,
# and the vertical profile is exactly the variable an occlusion study sweeps.
# The azimuth therefore advances by k * 137.5 deg per EMITTED leaf, so
# consecutive emitted leaves sit at a real phyllotactic separation.


def derive_leaf_band(model_path, leaves_below=LEAVES_BELOW_HARVEST_TRUSS):
    """Read the leaf band off the scaffold instead of transcribing it.

    Returns (base_z, top_z, info) in the ATTACH LINK's frame, or None when the
    model carries no lumped internode/peduncle cylinders to measure -- which is
    the bench proxy, and there the legacy top-down path is correct anyway.

    DERIVED, NOT DECLARED, DELIBERATELY. `stem_top_z = 1.600` was a transcribed
    constant that went stale the moment D-38 grew the plant from 16 internodes
    to 30, and nothing failed -- the canopy just stopped covering the crop. The
    band is now recomputed from the model being grafted, so a regenerated plant
    of any height gets a canopy in the right place or the graft refuses.
    """
    import xml.etree.ElementTree as ET
    txt = re.sub(r"<!--.*?-->", "", open(model_path).read(), flags=re.S)
    model = ET.fromstring(txt).find("model")
    if model is None:
        return None
    internodes, trusses = [], []
    for link in model.findall("link"):
        for g in link.findall("collision"):
            core = g.get("name", "").split("lump__", 1)[-1]
            cyl = g.find("geometry/cylinder")
            if cyl is None or g.find("pose") is None:
                continue
            z = float(g.find("pose").text.split()[2])
            L = float(cyl.find("length").text)
            if re.match(r"^p\d+_i\d+", core):
                internodes.append((z, L))
            elif re.match(r"^p\d+_t\d+_ped", core):
                trusses.append(z)
    if not internodes or not trusses:
        return None
    internode = sum(L for _, L in internodes) / len(internodes)
    # A leaf attaches at a NODE, not at an arbitrary height. The node is the top
    # of an internode, which is also where a truss emerges -- so snapping leaves
    # to these keeps foliage and trusses on the same phyllotactic scaffold
    # instead of interleaving them at a fabricated pitch.
    nodes = sorted(z + L / 2.0 for z, L in internodes)
    stem_top = nodes[-1]
    harvest_truss = min(trusses)          # lowest truss = oldest = ripest
    base = harvest_truss - leaves_below * internode
    return base, stem_top, dict(internode=internode, stem_top=stem_top,
                                harvest_truss=harvest_truss, nodes=nodes,
                                n_internodes=len(internodes),
                                n_trusses=len(trusses))


def _rot_zyx(yaw, pitch, roll=0.0):
    return "%.6f %.6f %.6f" % (roll, pitch, yaw)


def _mat(rgb, transparency):
    """Inline PBR material. No .material script - Fortress ignores those."""
    r, g, b = rgb
    return (
        "          <material>\n"
        "            <ambient>%.3f %.3f %.3f 1</ambient>\n"
        "            <diffuse>%.3f %.3f %.3f 1</diffuse>\n"
        "            <specular>0.08 0.10 0.07 1</specular>\n"
        "            <pbr>\n"
        "              <metal>\n"
        "                <roughness>0.85</roughness>\n"
        "                <metalness>0.0</metalness>\n"
        "              </metal>\n"
        "            </pbr>\n"
        "            <double_sided>true</double_sided>\n"
        "          </material>\n"
        "          <transparency>%.3f</transparency>\n"
        % (r * 0.45, g * 0.45, b * 0.45, r, g, b, transparency))


def _blade(T, ll, lw):
    """One leaflet blade: the SHARED mesh, scaled to this leaflet's size.

    ONE MESH, INSTANCED. Every leaflet in the model points at the same
    `leaflet.obj` and differs only by <scale> and <pose>. Emitting a distinct
    mesh per leaflet would be ~150 files, ~150 loads and ~150 vertex buffers on
    a machine the development notes records as renderer-bound; instancing pays the load
    once. Per-leaflet variety comes from scale, azimuth and inclination, which
    the caller already randomises.

    WHY THE Z SCALE IS `ll` AND NOT A THICKNESS. The mesh is unit-framed:
    length 1.0 along +x, width 1.0 along +y, and a small extent in z that
    carries BOTH the blade thickness and the midrib's dihedral fold. Scaling z
    by the leaflet's LENGTH keeps the fold and the thickness proportional to
    the blade, which is what a real leaflet does -- a longer leaflet is not a
    longer sheet of the same paper. At the bio target's 0.06-0.09 m leaflets
    that puts blade thickness at 0.13-0.20 mm, inside the measured range.

    The <uri> is `model://<model>/leaflet.obj`, i.e. the mesh lives INSIDE the
    model directory. That is the only form that needs no new resource path and
    no setup.py change: setup.py installs `models/*/*` wholesale, and
    IGN_GAZEBO_RESOURCE_PATH already points at share/ua_ibvs_sim/models.
    """
    return ('          <geometry><mesh>'
            '<uri>model://%s/leaflet.obj</uri>'
            '<scale>%.5f %.5f %.5f</scale>'
            '</mesh></geometry>' % (T["model_uri"], ll, lw, ll))


def build(seed, T, band=None, nodes=None):
    """`band` is (base_z, top_z) from derive_leaf_band, or None for the legacy
    top-down layout at one true internode per leaf (correct on the bench proxy,
    whose whole stem is one sympodial unit). `nodes` is that model's real
    internode node heights, which band mode snaps its leaves onto."""
    rng = random.Random(seed)
    out = []
    a = out.append

    a(BEGIN)
    # NO DOUBLE HYPHEN ANYWHERE IN THIS COMMENT PROSE.
    #
    # `--` is ILLEGAL inside an XML comment, and `ign sdf -k` accepts it
    # anyway: Gazebo parses with TinyXML2, which is tolerant, while xacro and
    # Python's ElementTree parse with expat, which is not. This generator used
    # to print its own regeneration command here, flags and all -- so every
    # model it had ever touched reported "Valid." from `ign sdf -k` and threw
    # `not well-formed (invalid token)` in expat. MEASURED: both
    # models/tomato_plant/model.sdf and a freshly grafted
    # models/single_plant/model.sdf failed to parse at the line carrying the
    # flag. See the development notes, which records the trap.
    a("        <!-- seed=%d, target=%s. Regenerate with" % (seed, T["name"]))
    a("             scripts/make_leafy_plant.py; pass the seed and target")
    a("             above. Flags are omitted here on purpose: a double hyphen")
    a("             is not legal in XML comment prose.")
    a("             Morphology sources are in docs/crop_model_refs.md and in")
    a("             the generator's header. Angles and counts are used as")
    a("             published; leaf LENGTH deviates downward, per target, for")
    a("             the reason recorded beside it in TARGETS.")
    a("")
    a("             VISUAL ONLY, BY DESIGN. These leaflets carry no collision")
    a("             and no inertia: they are STATIC clutter, and a rigid")
    a("             collidable leaf would be harder than a real one. Dynamic")
    a("             occlusion is occluder_leaf's job and stays separate. -->")

    n_leaves = rng.randint(*T["leaf_count"])
    if band is not None:
        # BAND MODE. The canopy spans the de-leafed band derived from the model
        # (see derive_leaf_band and LEAVES_BELOW_HARVEST_TRUSS) and the leaf
        # budget is spread across it by DECIMATING the phyllotaxy.
        base_z, top_z = band
        # Candidate nodes inside the band, apex first. De-leafing counts DOWN
        # from the growing point, which is why the selection is indexed from the
        # top: the head always keeps its leaves, the cut is at the bottom.
        cand = [z for z in sorted(nodes or [], reverse=True)
                if base_z <= z <= top_z]
        if len(cand) >= 2:
            n_leaves = min(n_leaves, len(cand))
            step = (len(cand) - 1) / float(max(1, n_leaves - 1))
            leaf_z = [cand[int(round(i * step))] for i in range(n_leaves)]
            k = max(1, int(round(step)))
        else:                       # degenerate band: fall back to even spread
            leaf_z = None
            internode = (top_z - 0.005 - base_z) / max(1, n_leaves - 1)
            k = max(1, int(round(internode / (sum(INTERNODE_M) / 2.0))))
        top_leaf_z = None
    else:
        leaf_z = None
        # Legacy top-down: one true internode per leaf, laid from the top.
        internode = rng.uniform(*INTERNODE_M)
        top_leaf_z = T["stem_top_z"] - 0.005
        k = 1
    azimuth = rng.uniform(0.0, 360.0)
    azim_step = k * PHYLLOTAXY_DEG

    total_leaflets = 0
    emitted_leaves = 0
    for i in range(n_leaves):
        z = leaf_z[i] if leaf_z else (top_leaf_z - i * internode)
        if z < T["stem_base_z"] + 0.03:
            break
        emitted_leaves += 1
        azimuth = (azimuth + azim_step
                   + rng.uniform(-PHYLLOTAXY_JITTER_DEG,
                                 PHYLLOTAXY_JITTER_DEG)) % 360.0
        yaw = math.radians(azimuth)
        # Interpolate erect -> drooping down the stem (see PETIOLE_ELEV_*).
        # The gradient is indexed by REAL rank from the growing point, not by
        # emitted index: under decimation emitted leaf i stands in for real
        # rank i*k, so with k = 2 only the top emitted leaf is genuinely young.
        f_rank = min(1.0, (i * k) / 2.0)
        lo = (PETIOLE_ELEV_TOP_DEG[0] * (1 - f_rank)
              + PETIOLE_ELEV_BASE_DEG[0] * f_rank)
        hi = (PETIOLE_ELEV_TOP_DEG[1] * (1 - f_rank)
              + PETIOLE_ELEV_BASE_DEG[1] * f_rank)
        elev = math.radians(rng.uniform(lo, hi))
        leaf_len = rng.uniform(*T["leaf_len_m"])
        pairs = rng.randint(*LATERAL_PAIRS)

        # The link's own frame is the stem link, whose origin is at its
        # midpoint (pose z = 0.170 in the model). Visuals are expressed there.
        z_local = z - T["link_origin_z"]

        # --- rachis: a thin cylinder from the stem surface outward ----------
        # Cylinder's long axis is local z, so pitch it onto the leaf direction.
        rx = (T["stem_r"] + leaf_len / 2.0) * math.cos(elev) * math.cos(yaw)
        ry = (T["stem_r"] + leaf_len / 2.0) * math.cos(elev) * math.sin(yaw)
        rz = z_local + (T["stem_r"] + leaf_len / 2.0) * math.sin(elev)
        a('        <visual name="leaf%d_rachis">' % i)
        a('          <pose>%.5f %.5f %.5f %s</pose>'
          % (rx, ry, rz, _rot_zyx(yaw, math.pi / 2.0 - elev)))
        a('          <geometry><cylinder><radius>0.0018</radius>'
          '<length>%.5f</length></cylinder></geometry>' % leaf_len)
        a(_mat(RACHIS_RGB, 0.0).rstrip("\n"))
        a('        </visual>')

        # --- leaflets: opposite lateral pairs, then one terminal ------------
        for p in range(pairs):
            # Fractional position along the rachis, leaving the base bare
            # (a real petiole carries no leaflets for its first third).
            f = 0.38 + 0.62 * (p + 1) / (pairs + 1.0)
            # Leaflet area grows toward the tip (Koch et al. 2018).
            grow = 0.75 + 0.5 * f
            ll = leaf_len * rng.uniform(*LEAFLET_LEN_FRAC) * grow
            lw = ll / rng.uniform(*LEAFLET_ASPECT)
            d = T["stem_r"] + f * leaf_len
            bx = d * math.cos(elev) * math.cos(yaw)
            by = d * math.cos(elev) * math.sin(yaw)
            bz = z_local + d * math.sin(elev)
            for side in (-1, 1):
                # Lateral offset is perpendicular to the rachis, in the leaf
                # plane; each leaflet gets its own inclination so the canopy
                # has per-leaf normal variation rather than one flat sheet.
                incl = math.radians(rng.uniform(*LEAFLET_INCL_DEG))
                off = side * (lw / 2.0 + 0.004)
                ox = bx - off * math.sin(yaw)
                oy = by + off * math.cos(yaw)
                a('        <visual name="leaf%d_lf%d_%s">'
                  % (i, p, "l" if side < 0 else "r"))
                a('          <pose>%.5f %.5f %.5f %s</pose>'
                  % (ox, oy, bz, _rot_zyx(yaw, elev + incl)))
                a(_blade(T, ll, lw))
                a(_mat(LEAF_RGB, 0.06).rstrip("\n"))
                a('        </visual>')
                total_leaflets += 1

        # terminal leaflet, on the rachis axis at the tip
        ll = leaf_len * rng.uniform(*LEAFLET_LEN_FRAC) * TERMINAL_BONUS
        lw = ll / rng.uniform(*LEAFLET_ASPECT)
        d = T["stem_r"] + leaf_len + ll / 2.0 - 0.004
        incl = math.radians(rng.uniform(*LEAFLET_INCL_DEG))
        a('        <visual name="leaf%d_terminal">' % i)
        a('          <pose>%.5f %.5f %.5f %s</pose>'
          % (d * math.cos(elev) * math.cos(yaw),
             d * math.cos(elev) * math.sin(yaw),
             z_local + d * math.sin(elev),
             _rot_zyx(yaw, elev + incl)))
        a(_blade(T, ll, lw))
        a(_mat(LEAF_RGB, 0.06).rstrip("\n"))
        a('        </visual>')
        total_leaflets += 1

    a(END)
    return "\n".join(out), emitted_leaves, total_leaflets


def _graft(text, block, attach_link, model_path):
    """Replace the FOLIAGE region, or create it inside `attach_link`.

    The bench plant already carries the markers. The bio plant does not, and
    its foliage link is `plantation_base` -- a 127-link scaffold's world-fixed
    trunk link, not a tidy two-link proxy -- so the first graft has to find
    that link's closing tag specifically rather than the file's first one.
    """
    if BEGIN in text and END in text:
        return (text[:text.index(BEGIN)] + block
                + text[text.index(END) + len(END):])

    # Find `<link name="ATTACH"> ... </link>` and insert before its close.
    open_tag = '<link name="%s">' % attach_link
    i = text.find(open_tag)
    if i < 0:
        raise SystemExit(
            "no link named %r in %s. The foliage has to ride on a link that "
            "is already welded to the world; if this model has been "
            "regenerated with different link names, update TARGETS."
            % (attach_link, model_path))
    j = text.find("</link>", i)
    if j < 0:
        raise SystemExit("link %r in %s is never closed" % (attach_link, model_path))
    return text[:j] + block + "\n    " + text[j:]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=sorted(TARGETS), default="bio",
                    help="which plant to graft onto. DEFAULT bio: that is "
                         "what scene:=bio loads and what pick_place.launch.py "
                         "runs. bench = models/tomato_plant, three copies of "
                         "which make up scene:=bench.")
    ap.add_argument("--model", default=None,
                    help="override the target's model.sdf path")
    # AN OVERRIDE FOR MEASUREMENT, NOT A TUNING KNOB. The committed value lives
    # in TARGETS and carries its justification there; this exists so an A/B RTF
    # run can vary leaflet count WITHOUT editing the source between conditions,
    # which is the only way to keep the two builds otherwise byte-identical.
    # Whatever it is set to is printed, so a model built with an override can
    # never be mistaken for the shipped one.
    ap.add_argument("--leaf-count", nargs=2, type=int, metavar=("LO", "HI"),
                    default=None,
                    help="override the target's leaf_count for one build")
    args = ap.parse_args()

    T = dict(TARGETS[args.target])
    if args.leaf_count:
        T["leaf_count"] = tuple(args.leaf_count)
        print("!! leaf_count OVERRIDDEN to %s (TARGETS says %s) -- this build "
              "is NOT the shipped configuration"
              % (T["leaf_count"], TARGETS[args.target]["leaf_count"]))
    if args.model:
        T["model"] = os.path.dirname(os.path.abspath(args.model))
    model_sdf = args.model or os.path.join(T["model"], "model.sdf")

    # THE MESH LIVES BESIDE THE MODEL IT SERVES. `model://<name>/leaflet.obj`
    # resolves through IGN_GAZEBO_RESOURCE_PATH with no new path entry, and
    # setup.py's `models/*/*` glob installs it with no change. Generated here
    # rather than committed by hand so the .obj and the <scale> that assumes a
    # unit frame can never drift apart.
    mesh_dir = os.path.dirname(model_sdf)
    mesh_path = os.path.join(mesh_dir, "leaflet.obj")
    gen = os.path.join(HERE, "generate_leaflet_mesh.py")
    rc = subprocess.call([sys.executable, gen, "--out", mesh_dir])
    if rc != 0 or not os.path.exists(mesh_path):
        raise SystemExit("generate_leaflet_mesh.py failed (rc=%d); no mesh at %s"
                         % (rc, mesh_path))

    # DERIVE THE LEAF BAND FROM THE MODEL, do not transcribe it. On a scaffold
    # carrying lumped internode and peduncle cylinders this returns the de-leafed
    # band; on the bench proxy it returns None and the legacy top-down layout is
    # used, which is correct there.
    band = None
    derived = derive_leaf_band(model_sdf)
    if derived is not None:
        base_z, top_z, info = derived
        band = (base_z, top_z)
        k_eff = (top_z - 0.005 - base_z) / max(1, T["leaf_count"][1] - 1)
        print("  leaf band DERIVED from %s:" % os.path.basename(model_sdf))
        print("    %d internodes, mean %.4f m; %d trusses; harvest truss z %.4f"
              % (info["n_internodes"], info["internode"], info["n_trusses"],
                 info["harvest_truss"]))
        print("    de-leafed to %d leaves below the harvest truss (Raya 2024 "
              "control)" % LEAVES_BELOW_HARVEST_TRUSS)
        print("    band z %.4f .. %.4f m; pitch ~%.4f m = %.1fx the true "
              "internode (decimation)" % (base_z, top_z, k_eff,
                                          k_eff / info["internode"]))
    elif args.target == "bio":
        raise SystemExit(
            "refusing to graft: %s carries no lumped internode/peduncle "
            "cylinders, so the de-leafed band cannot be derived. The bio "
            "scaffold must have them; has the model changed?" % model_sdf)

    block, n_leaves, n_leaflets = build(args.seed, T, band=band,
                                       nodes=(derived[2]["nodes"] if derived else None))
    text = open(model_sdf).read()
    text = _graft(text, block, T["attach_link"], model_sdf)
    open(model_sdf, "w").write(text)

    print("%s [target=%s]: %d compound leaves, %d leaflets, seed %d"
          % (os.path.relpath(model_sdf), args.target, n_leaves, n_leaflets,
             args.seed))
    print("  mesh: %s (ONE mesh, instanced %d times)"
          % (os.path.relpath(mesh_path), n_leaflets))
    print("  visuals added: %d (0 collisions, 0 new links, 0 new joints)"
          % (n_leaflets + n_leaves))


if __name__ == "__main__":
    main()
