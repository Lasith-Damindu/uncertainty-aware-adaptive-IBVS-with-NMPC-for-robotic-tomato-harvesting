#!/usr/bin/env python3
"""Extract the harvest scaffold and fruit anchors from a generated plant SDF.

Run with python3 make_single_plant.py --help, or scripts/regen_bio_plant.sh.
Fruit bodies are removed from their carrier links while the canopy joints and
compliance remain. The anchor YAML records carrier frames, offsets, radii,
masses and ripeness for the ROS 2 fruit_field node to spawn independent fruit.
Inertia floors match condition_sdf_inertia.py. This utility imports no ROS.
"""

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET

# Same floors condition_sdf_inertia.py uses. Imported as literals rather than
# from that module because it is a script, not an importable package.
MIN_MASS = 5.0e-4        # kg
MIN_INERTIA = 1.0e-7     # kg m^2

FRUIT_LINK_RE = re.compile(r"^(p\d+_t\d+_f\d+)_ped2$")
MAT_RE = re.compile(r"tomato/mat_([a-z_]+)")

# The six USDA stages the biophysics config defines, in ripening order. Used to
# sanity-check what we read out of the material names.
STAGES = ["green", "breaker", "turning", "pink", "light_red", "red"]


def parse_pose(text):
    """SDF <pose> -> (x, y, z). Rotation is ignored: the fruit core is a sphere
    lumped on a fixed joint, so its orientation carries no information."""
    v = [float(t) for t in text.split()]
    return v[0], v[1], v[2]


def strip_fruit(link, fid):
    """Remove the fruit body from one carrier link; return its description.

    Returns None if the link does not actually carry a fruit core, so a plant
    whose trusses are not all fruiting does not silently produce empty anchors.
    """
    core_col = None
    for c in list(link.findall("collision")):
        if "_core_collision" in c.get("name", ""):
            core_col = c
            link.remove(c)
    if core_col is None:
        return None

    # THIS IS THE CORE PRIMITIVE, NOT THE FRUIT, AND THE TWO DIFFER BY LOD.
    # A fruit at --lod 0 is one sphere, so core == fruit. At lod >= 1 the fruit
    # is a core plus a shell of node links, and this sphere is only the core:
    # MEASURED on the D-43 Bathiya plant, core/equatorial radius was 0.962 at
    # lod 1 and 0.550 at lod 2. Reading the anchor's radius off it therefore
    # made three of sixteen fruit spawn at 55% diameter and 35% mass, silently,
    # because the number looked plausible. The anchor's radius and mass now come
    # from the generator's ANNOTATIONS -- the declared cultivar geometry -- and
    # this value is kept only to cross-check against them. See D-44.
    core_radius = float(core_col.find("geometry/sphere/radius").text)
    offset = parse_pose(core_col.find("pose").text)

    # Skin friction, taken from the model rather than assumed, so the free fruit
    # keeps the tribology the generator derived from tomato_biophysics.yaml.
    mu_el = core_col.find("surface/friction/ode/mu")
    mu = float(mu_el.text) if mu_el is not None else None

    stage = None
    for v in list(link.findall("visual")):
        if "_core_visual_" in v.get("name", ""):
            # visual_1 is the fruit sphere and carries the ripeness material;
            # visual_2..6 are the calyx boxes and carry mat_calyx.
            script = v.find("material/script/name")
            if script is not None:
                m = MAT_RE.search(script.text or "")
                if m and m.group(1) != "calyx":
                    stage = m.group(1)
            link.remove(v)

    # The carrier link's inertial lumps pedicel stub + fruit. With the fruit
    # gone, what is left is the stub, so drop to the floor rather than leave the
    # link claiming the fruit's mass -- otherwise the scaffold weighs as much
    # loaded as unloaded and the truss sags as if nothing had been picked.
    inertial = link.find("inertial")
    mass = None
    if inertial is not None:
        mass_el = inertial.find("mass")
        if mass_el is not None:
            mass = float(mass_el.text)
            mass_el.text = "%g" % MIN_MASS
        it = inertial.find("inertia")
        if it is not None:
            for tag in ("ixx", "iyy", "izz"):
                e = it.find(tag)
                if e is not None:
                    e.text = "%g" % MIN_INERTIA
            for tag in ("ixy", "ixz", "iyz"):
                e = it.find(tag)
                if e is not None:
                    e.text = "0"
        # The lumped inertial pose pointed at the fruit centre; with the fruit
        # gone it must sit on the stub or the link's COM hangs in mid-air.
        p = inertial.find("pose")
        if p is not None:
            inertial.remove(p)

    return {
        "id": fid,
        "link": link.get("name"),
        "offset": [round(o, 6) for o in offset],
        # Filled in from the annotations by `apply_annotations`. Left as the
        # LOD-dependent primitive here ONLY so that a run without annotations
        # still produces a table -- and shouts about it.
        "radius_m": round(core_radius, 6),
        "diameter_mm": round(core_radius * 2000.0, 2),
        "mass_kg": round(mass, 6) if mass else None,
        "core_radius_m": round(core_radius, 6),
        "link_mass_kg": round(mass, 6) if mass else None,
        "ripeness": stage,
        "mu": mu,
    }


#: a fruit site's leftover deformable-shell element, whole, with its indent
SHELL_BLOCK = re.compile(
    r'\n[ \t]*<(link|joint) name="(p\d+_t\d+_f\d+_n\d\d(?:_a1|_a2|_t1|_t2|_r)?)"[^>]*>.*?</\1>',
    re.S)


def drop_fruit_shells_text(sdf_text):
    """Remove the leftover deformable shells (v6 step 1, user decision
    2026-10-28, the same bug fix as make_aoc_plant.drop_fruit_shells): the
    generator's --deformable-count fruit carry an 18-link shell on prismatic
    springs whose core this script strips, so what remains is welded to ped2,
    stays on the plant after a detach, adds 65 % of the fruit's mass on top of
    the spawned body's, and collides with its own fruit (plantfix pp_a4: the
    finger touched p00_t00_f00_n00/n03). Text-level, so every other byte of the
    scaffold is unchanged. Returns (text, number of elements removed)."""
    return SHELL_BLOCK.subn("", sdf_text)


def audit_scaffold(sdf_text, anchors, cultivar, strict=True):
    """make_aoc_plant.audit_fruit_bodies on this scaffold: every anchor's size
    and mass are its cultivar's, and nothing but the pedicel chain hangs on
    the plant side of a fruit site. One check for both plants."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_aoc_plant as G
    import yaml
    bio = yaml.safe_load(open(G.BIO))
    links = re.findall(r'<link name="p\d+_t\d+_f\d+_\w+">.*?</link>', sdf_text, re.S)
    G.audit_fruit_bodies(links, anchors, bio, cultivar, strict=strict)


def apply_to_scaffold(sdf_path, anchors_path, shell):
    """Bring an INSTALLED scaffold in line without regenerating it (the
    pipeline also grafts foliage and re-derives scene constants): drop the
    shells in place and run the fruit-body audit against its anchor table."""
    import yaml
    text = open(sdf_path).read()
    doc = yaml.safe_load(open(anchors_path))
    if shell == "drop":
        text, n = drop_fruit_shells_text(text)
        print("SHELLS   dropped %d links/joints of leftover fruit shells" % n)
    audit_scaffold(text, doc["fruit_anchors"], doc["meta"]["cultivar"], strict=shell == "drop")
    open(sdf_path, "w").write(text)


def add_abscission_joint_states(model, anchors):
    """Publish the 32 abscission joint angles, and NOTHING ELSE.

    WHY THE SCAFFOLD HAS TO PUBLISH THESE. `abscission_node` decides detachment
    from the moment at the knuckle, `M = k_knuckle * |theta|`. `theta` is a joint
    angle. Inferring it from the fruit's DISPLACEMENT does not work on this rig
    and cannot be made to: the compliance is shared with the truss joint `pj1`,
    which MEASURED saturates at exactly its +/-1.5 rad limit while the knuckle is
    still at ~3% of its own -- so past saturation the structure is rigid, force
    rises with no displacement at all, and any stretch-based estimate reads zero
    change exactly where detachment happens. The angle has to come from the
    simulator. See D-43 step (b).

    RESTRICTED TO 32 JOINTS ON PURPOSE. `JointStatePublisher` with no
    `<joint_name>` publishes every joint in the model -- 119 here, and 94 on the
    aoc plant, where make_aoc_plant.py's own comment calls that "RTF this world
    cannot spare". The two abscission joints per fruit are the only ones any
    consumer reads, so they are the only ones emitted.
    """
    names = []
    for a in anchors:
        names += [a["id"] + "_abscission_x", a["id"] + "_abscission_y"]
    declared = {j.get("name") for j in model.findall("joint")}
    missing = [n for n in names if n not in declared]
    if missing:
        raise SystemExit(
            "the scaffold does not declare %d of the %d abscission joints the "
            "anchor table implies (first: %s). Refusing to emit a publisher for "
            "joints that do not exist -- abscission_node would wait forever for "
            "an angle that never arrives." % (len(missing), len(names), missing[0]))
    pl = ET.SubElement(model, "plugin")
    pl.set("filename", "ignition-gazebo-joint-state-publisher-system")
    pl.set("name", "ignition::gazebo::systems::JointStatePublisher")
    for n in names:
        ET.SubElement(pl, "joint_name").text = n
    return len(names)


def apply_annotations(anchors, path):
    """Take radius and mass from the DECLARED cultivar geometry, not the SDF.

    `generate_plantation.py` writes one annotation per fruit carrying
    `diameter_m` and `mass_kg` sampled from `tomato_biophysics.yaml`'s cultivar
    entry. Those are the fruit. The scaffold's `*_core_collision` sphere and the
    carrier link's lumped mass are what is LEFT of the fruit at the current
    `--lod`, which is a different quantity and, at lod 2, a much smaller one.

    `fruit_field` spawns `models/tomato_fruit` -- a single sphere -- so the LOD
    shell never reaches the running scene at all. The radius that belongs in the
    anchor table is therefore unambiguously the equatorial one.

    Returns (n_applied, discrepancies) where a discrepancy is
    (id, core_r, true_r, link_mass, true_mass) for every anchor whose primitive
    disagreed with the annotation by more than 1%. That list is the permanent
    guard: it is printed on every regeneration, so this cannot silently return.
    """
    import json
    with open(path) as fh:
        ann = {f["id"]: f for f in json.load(fh)["fruit"]}
    missing = [a["id"] for a in anchors if a["id"] not in ann]
    if missing:
        raise SystemExit(
            "annotations %s carry no entry for %d anchor(s): %s\n"
            "The annotations and the SDF must come from the SAME generator run."
            % (path, len(missing), ", ".join(missing[:5])))
    disc = []
    for a in anchors:
        f = ann[a["id"]]
        r = f["diameter_m"] * 0.5
        m = f["mass_kg"]
        if (abs(a["core_radius_m"] - r) > 0.01 * r or
                (a["link_mass_kg"] and abs(a["link_mass_kg"] - m) > 0.01 * m)):
            disc.append((a["id"], a["core_radius_m"], r, a["link_mass_kg"], m))
        a["radius_m"] = round(r, 6)
        a["diameter_mm"] = round(r * 2000.0, 2)
        a["mass_kg"] = round(m, 6)
    return len(anchors), disc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="", help="tomato_plant_bio/model.sdf (required "
                    "unless --apply-to)")
    ap.add_argument("--out-sdf", default="", help="single_plant/model.sdf (required "
                    "unless --apply-to)")
    ap.add_argument("--out-anchors", required=True, help="fruit_anchors.yaml")
    ap.add_argument("--model-name", default="single_plant")
    ap.add_argument("--annotations", default="",
                    help="generator annotations JSON (<urdf stem>_annotations"
                         ".json). REQUIRED unless --allow-lod-radius: without "
                         "it the anchor radius is the LOD-dependent core "
                         "primitive, not the fruit.")
    ap.add_argument("--allow-lod-radius", action="store_true",
                    help="write the LOD core primitive as the anchor radius. "
                         "Only correct at --lod 0. See D-44.")
    # v6 step 1 (user decision 2026-10-28, bug fix): drop the leftover fruit
    # shells (drop_fruit_shells_text); copied keeps them.
    ap.add_argument("--fruit-shell", choices=("drop", "copied"), default="drop")
    ap.add_argument("--cultivar", default="",
                    help="cultivar for the fruit-body audit (the anchors' own)")
    ap.add_argument("--apply-to", default="",
                    help="instead of generating: drop shells in this INSTALLED scaffold "
                         "and audit it against --out-anchors")
    args = ap.parse_args()
    if args.apply_to:
        apply_to_scaffold(args.apply_to, args.out_anchors, args.fruit_shell)
        return
    if not args.src or not args.out_sdf:
        ap.error("--src and --out-sdf are required unless --apply-to")
    if not args.annotations and not args.allow_lod_radius:
        # REFUSE rather than default. This is the exact failure mode D-44
        # records: the wrong number is PLAUSIBLE, so nothing downstream can
        # detect it, and it reached the running scene for three of sixteen
        # fruit at 55% diameter and 35% mass.
        default = None
        sys.exit(
            "refusing to write an anchor table without --annotations.\n"
            "  The anchor radius must come from the DECLARED cultivar geometry.\n"
            "  Read back from the SDF it is the *_core_collision sphere, which\n"
            "  at --lod 1 is 0.962x the fruit and at --lod 2 is 0.550x -- and\n"
            "  the number looks plausible either way.\n"
            "  Pass  --annotations <urdf stem>_annotations.json\n"
            "  or    --allow-lod-radius   (only correct at --lod 0).")

    tree = ET.parse(args.src)
    root = tree.getroot()
    model = root.find("model")
    if model is None:
        sys.exit("no <model> in %s" % args.src)
    src_name = model.get("name")
    model.set("name", args.model_name)

    anchors = []
    for link in model.findall("link"):
        m = FRUIT_LINK_RE.match(link.get("name", ""))
        if not m:
            continue
        a = strip_fruit(link, m.group(1))
        if a is not None:
            anchors.append(a)

    if not anchors:
        sys.exit("found no fruit carrier links matching *_ped2 with a core "
                 "collision -- has the source model changed?")

    # Deterministic order. The source SDF lists truss 02 first, which would make
    # 'fruit_00' the TOP fruit and quietly invert any bottom-up pick order.
    # Sorting by name puts t00 (lowest truss) first.
    anchors.sort(key=lambda a: a["id"])
    for i, a in enumerate(anchors):
        a["name"] = "fruit_%02d" % i

    disc = []
    if args.annotations:
        _n, disc = apply_annotations(anchors, args.annotations)

    add_abscission_joint_states(model, anchors)

    os.makedirs(os.path.dirname(args.out_sdf), exist_ok=True)
    tree.write(args.out_sdf, encoding="utf-8", xml_declaration=True)
    if args.fruit_shell == "drop":
        text, n = drop_fruit_shells_text(open(args.out_sdf).read())
        open(args.out_sdf, "w").write(text)
        print("    shells: dropped %d links/joints of leftover fruit shells" % n)
    if args.cultivar:
        audit_scaffold(open(args.out_sdf).read(), anchors, args.cultivar,
                       strict=args.fruit_shell == "drop")
    else:
        print("    fruit-body audit SKIPPED: no --cultivar")

    bad = [a for a in anchors if a["ripeness"] not in STAGES]
    with open(args.out_anchors, "w") as fh:
        fh.write("# GENERATED by make_single_plant.py -- do not edit by hand.\n")
        fh.write("# Source model: %s (model name '%s')\n" % (args.src, src_name))
        fh.write("#\n")
        fh.write("# One entry per fruit site on the scaffold. 'link' is the\n")
        fh.write("# scaffold link the fruit hangs from and 'offset' is the fruit\n")
        fh.write("# centre in that link's frame -- together they are the pedicel\n")
        fh.write("# attachment point that abscission_node.py springs against.\n")
        fh.write("# Ripeness, mu and the offset are read out of the source model.\n")
        fh.write("#\n")
        fh.write("# radius_m / diameter_mm / mass_kg come from the GENERATOR\n")
        fh.write("# ANNOTATIONS -- the declared cultivar geometry -- and NOT from\n")
        fh.write("# the scaffold's *_core_collision sphere or its carrier link\n")
        fh.write("# mass. Those are the LOD-dependent remnant of the fruit, 0.962x\n")
        fh.write("# the equatorial radius at --lod 1 and 0.550x at --lod 2, and\n")
        fh.write("# reading them here spawned three of sixteen fruit at 55%%\n")
        fh.write("# diameter and 35%% mass. See D-44.\n")
        fh.write("fruit_anchors:\n")
        for a in anchors:
            fh.write("  - name: %s\n" % a["name"])
            fh.write("    id: %s\n" % a["id"])
            fh.write("    link: %s\n" % a["link"])
            fh.write("    offset: [%.6f, %.6f, %.6f]\n" % tuple(a["offset"]))
            fh.write("    radius_m: %.6f\n" % a["radius_m"])
            fh.write("    diameter_mm: %.2f\n" % a["diameter_mm"])
            fh.write("    mass_kg: %.6f\n" % (a["mass_kg"] or 0.0))
            fh.write("    ripeness: %s\n" % (a["ripeness"] or "unknown"))
            if a["mu"] is not None:
                fh.write("    mu: %.3f\n" % a["mu"])

    print("==> scaffold : %s  (model '%s')" % (args.out_sdf, args.model_name))
    print("==> anchors  : %s  (%d fruit sites)" % (args.out_anchors, len(anchors)))
    print("    joint states: %d abscission joints published (2 per fruit); no "
          "other joint is" % (2 * len(anchors)))
    print("    diameters %.1f .. %.1f mm" % (min(a["diameter_mm"] for a in anchors),
                                             max(a["diameter_mm"] for a in anchors)))
    if args.annotations:
        print("    radius/mass source: %s (declared cultivar geometry)"
              % os.path.basename(args.annotations))
        if disc:
            print("    LOD REMNANT vs FRUIT -- %d of %d anchors differ by >1%%; "
                  "the anchor table carries the FRUIT column:" % (len(disc), len(anchors)))
            print("      %-14s %10s %10s %10s %10s" %
                  ("id", "core_r_mm", "fruit_r_mm", "link_m_g", "fruit_m_g"))
            for i, cr, tr, lm, tm in disc:
                print("      %-14s %10.3f %10.3f %10.2f %10.2f"
                      % (i, cr * 1000, tr * 1000, (lm or 0) * 1000, tm * 1000))
        else:
            print("    LOD remnant agrees with the declared geometry to 1%% on "
                  "all %d anchors (expected only at --lod 0)." % len(anchors))
    else:
        print("    *** radius/mass are the LOD CORE PRIMITIVE (--allow-lod-radius). "
              "Correct only at --lod 0. ***", file=sys.stderr)
    seen = {}
    for a in anchors:
        seen[a["ripeness"]] = seen.get(a["ripeness"], 0) + 1
    print("    ripeness  : %s" % ", ".join("%s=%d" % kv for kv in sorted(seen.items())))
    if bad:
        print("    WARNING: %d fruit had no recognisable ripeness material: %s"
              % (len(bad), ", ".join(a["name"] for a in bad)), file=sys.stderr)
    # Prove the strip actually happened rather than trusting it.
    body = open(args.out_sdf).read()
    for token in ("_core_collision", "_core_visual_"):
        n = body.count(token)
        print("    residual '%s' in scaffold: %d %s"
              % (token, n, "OK" if n == 0 else "*** STILL PRESENT ***"))
        if n:
            sys.exit(1)


if __name__ == "__main__":
    main()
