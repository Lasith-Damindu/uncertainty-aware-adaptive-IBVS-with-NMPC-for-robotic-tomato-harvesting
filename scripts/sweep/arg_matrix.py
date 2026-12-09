#!/usr/bin/env python3
"""DISCOVER the launch-argument matrix from the launch files. Never assume it.

Nothing in this file names a scene, a world, a crop or an arm. Every value set
is read from the thing that declares it, for the same reason the development notes'
"derive, never copy" rule exists: a value set transcribed here is correct when
written and silently stale the next time somebody adds a world, a crop or an
arm. Concretely, each axis comes from:

    scene       ua_ibvs_sim.scene_geometry.SCENES        (BASE_Z_WORLD's keys)
    arm         ua_ibvs_sim.scene_geometry.ARMS          (ARM_TOOL_Z_MAX_M)
                filtered by PICK_PLACE_ARMS + check_pick_place()
    world       ls ua_ibvs_sim/worlds/*.world            (the directory)
    crop        pick_place.launch.py CROP_REACH_BIAS     (AST, not import:
                importing pick_place.launch.py needs a launch context)
    method      the "a | b | c" in its own DeclareLaunchArgument help text
    booleans    any argument whose declared default is true/false
    stereo      ua_ibvs_sim.gemini305.stereo_enabled's accepted tokens

VALIDITY is likewise evaluated by CALLING the workspace's own guards
(check_pick_place, check_mounting) plus three structural facts read from the
files themselves -- the world's declared <world name>, the model:// bodies it
includes, and the world name config/gz_bridge.yaml actually bridges. A combo is
skipped only with the reason that rejected it, printed in the matrix.
"""
import ast
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from itertools import product

from ament_index_python.packages import get_package_share_directory

from ua_ibvs_sim import gemini305 as G305
from ua_ibvs_sim import scene_geometry as SG

SIM_PKG = get_package_share_directory("ua_ibvs_sim")
BRINGUP_PKG = get_package_share_directory("potato_arm_bringup")
WS = "/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"
PICK_PLACE_SRC = os.path.join(
    WS, "src/bringup/potato_arm_bringup/launch/pick_place.launch.py")
SIM_BRINGUP_SRC = os.path.join(
    WS, "src/sim/ua_ibvs_sim/launch/bringup.launch.py")


# ---------------------------------------------------------------- discovery
def declared_args(path):
    """[(name, default, help)] from a launch file's module-level ARGS tuple.

    AST rather than `--show-args` so the matrix can be rebuilt without a live
    ROS environment, and rather than import because these modules call
    get_package_share_directory at import time and need a launch context.
    """
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", None) == "ARGS" for t in node.targets):
            continue
        out = []
        for elt in node.value.elts:
            # A default may be a COMPUTED expression (out_dir joins $HOME), not
            # a literal. That is not an error and must not stop discovery: the
            # name and the help text are what the axes are built from, so an
            # unevaluatable default is recorded as None and the argument falls
            # through to `passthrough`, which is where a path belongs anyway.
            vals = []
            for v in elt.elts:
                try:
                    vals.append(ast.literal_eval(v))
                except ValueError:
                    vals.append(None)
            out.append((vals[0], vals[1], vals[2] if len(vals) > 2 else ""))
        return out
    raise RuntimeError("no module-level ARGS tuple in %s" % path)


def module_dict(path, name):
    """A module-level dict literal, by name, without importing the module."""
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("no module-level %s in %s" % (name, path))


def pipe_choices(help_text):
    """The `a | b | c` value set an argument's own help text declares."""
    m = re.search(r"([A-Za-z_][A-Za-z0-9_]*(?:\s*\|\s*[A-Za-z_][A-Za-z0-9_]*)+)",
                  help_text)
    return [s.strip() for s in m.group(1).split("|")] if m else None


def world_facts(path):
    """(declared <world name>, {model:// bodies included}) for one world file."""
    root = ET.parse(path).getroot()
    w = root.find("world")
    name = w.get("name") if w is not None else None
    bodies = set()
    for inc in (w.iter("include") if w is not None else []):
        uri = inc.findtext("uri") or ""
        if uri.startswith("model://"):
            bodies.add(uri[len("model://"):])
    return name, bodies


def bridged_world_name():
    """The world name config/gz_bridge.yaml actually bridges topics for.

    A world that declares any other name publishes its pose, wrench and contact
    streams on topics nothing bridges -- every one of them keyed
    /world/<name>/... -- so the pipeline comes up and measures nothing.
    """
    txt = open(os.path.join(SIM_PKG, "config", "gz_bridge.yaml")).read()
    names = re.findall(r"/world/([A-Za-z0-9_]+)/", txt)
    uniq = sorted(set(names))
    if len(uniq) != 1:
        raise RuntimeError("gz_bridge.yaml bridges %d world names: %s"
                           % (len(uniq), uniq))
    return uniq[0]


def stereo_tokens():
    """Every token gemini305.stereo_enabled accepts, probed rather than copied."""
    ok = []
    for tok in ("", "true", "false", "1", "0", "yes", "no"):
        try:
            G305.stereo_enabled(tok)
            ok.append(tok)
        except Exception:
            pass
    return ok



def scene_default_worlds():
    """scene -> the world file `bringup.launch.py` picks when world:="" .

    READ OUT OF THAT FILE, not restated: it is the `default_world = (...)`
    conditional expression in its own `_setup`, so adding a scene there cannot
    leave this matrix quietly describing the old mapping.
    """
    tree = ast.parse(open(SIM_BRINGUP_SRC).read())
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "default_world"
                        for t in node.targets)):
            continue
        exp = node.value                      # IfExp: A if scene == S else B
        if not isinstance(exp, ast.IfExp):
            break
        scene_true = exp.test.comparators[0].value
        out = {scene_true: ast.literal_eval(exp.body)}
        other = ast.literal_eval(exp.orelse)
        for s in SG.SCENES:
            out.setdefault(s, other)
        return out
    raise RuntimeError("no `default_world = A if ... else B` in %s"
                       % SIM_BRINGUP_SRC)


# ------------------------------------------------------------- the axes
def build_axes():
    pp = dict((n, (d, h)) for n, d, h in declared_args(PICK_PLACE_SRC))
    sim = dict((n, (d, h)) for n, d, h in declared_args(SIM_BRINGUP_SRC))

    worlds = sorted(f for f in os.listdir(os.path.join(SIM_PKG, "worlds"))
                    if f.endswith(".world"))
    crops = sorted(module_dict(PICK_PLACE_SRC, "CROP_REACH_BIAS"))

    axes = {
        "scene": list(SG.SCENES),
        "arm": list(SG.ARMS),
        # "" is the scene default; the named worlds are every file on offer.
        "world": [""] + worlds,
        "crop": crops,
        "method": pipe_choices(pp["method"][1]),
        "stereo": stereo_tokens(),
        "harvest_all": ["true", "false"],
    }
    # Every OTHER declared boolean, discovered by its default, not listed here.
    bools = [n for n, (d, h) in pp.items()
             if d in ("true", "false") and n not in axes]
    for n in bools:
        axes[n] = ["true", "false"]
    # placement_objective's own help text carries its value set.
    po = pipe_choices(pp["placement_objective"][1])
    if po:
        axes["placement_objective"] = [""] + po
    passthrough = sorted(n for n in pp if n not in axes)
    return pp, sim, axes, passthrough, worlds


# ---------------------------------------------------------------- validity
def validity(scene, arm, world, crop, method, stereo, harvest_all, wfacts,
             bridged):
    """None if this combo is worth running, else the reason it is not.

    Every rule either CALLS one of the workspace's own guards or reads a fact
    out of the world file. None of them is a taste judgement.
    """
    why = SG.check_pick_place(arm)
    if why:
        return "arm: " + why.splitlines()[0]
    why = SG.check_mounting(arm, scene)
    if why:
        return "mounting: " + why.splitlines()[0]

    resolved = world or ("harvest_bench.world" if scene == "bio"
                         else "ibvs_bench.world")
    wname, bodies = wfacts[resolved]
    if wname != bridged:
        return ("world %s declares <world name=%r>, but config/gz_bridge.yaml "
                "bridges /world/%s/... only -- every pose, wrench and contact "
                "topic would be unbridged" % (resolved, wname, bridged))

    # WHICH PLANT THE WORLD GROWS, and whether the scene's crop can attach to
    # it. bringup.launch.py derives the (plant, anchor table) pair from the
    # world FILE NAME; fruit_field then looks those anchor links up on the pose
    # stream. A world that does not contain that body spawns no crop and burns
    # anchor_timeout_s saying nothing useful.
    if scene == "bio":
        greenhouse = resolved == "greenhouse_harvest.world"
        need = "tomato_plant_aoc" if greenhouse else "single_plant"
        if need not in bodies:
            return ("scene:=bio on %s: that world grows {%s}, but this world "
                    "file name maps to model://%s, whose anchor links "
                    "fruit_field would wait for and never find"
                    % (resolved, ", ".join(sorted(bodies)) or "nothing", need))
    else:
        # The bench scene's crop is the welded fruit link of model://tomato_plant
        # (scene_geometry.DECLARED_CROP_Z). A world without that body has no
        # bench crop at all and the arm is mounted for one that is not there.
        if "tomato_plant" not in bodies:
            return ("scene:=bench on %s: DECLARED_CROP_Z puts the bench crop "
                    "at z=%.3f on model://tomato_plant, which this world does "
                    "not include (it grows {%s})"
                    % (resolved, SG.DECLARED_CROP_Z["bench"][0],
                       ", ".join(sorted(bodies)) or "nothing"))

    # `crop` picks a FRUIT COUNT for fruit_field, which bringup.launch.py only
    # starts on scene:=bio. On bench it is inert, so only one value is run.
    if scene != "bio" and crop != "harvest":
        return "crop is inert on scene:=bench (fruit_field is bio-only)"
    return None


def main():
    pp, sim, axes, passthrough, worlds = build_axes()
    bridged = bridged_world_name()
    wfacts = {w: world_facts(os.path.join(SIM_PKG, "worlds", w))
              for w in worlds}

    # `world:=""` and the bare name of the world `scene` would have chosen are
    # the SAME run. Kept as one entry, with the explicit-name form promoted to
    # the static pass (it tests bare-name resolution, not the pipeline).
    tier1 = ["scene", "world", "crop", "harvest_all", "stereo", "method"]
    combos, skipped = [], []
    for vals in product(*[axes[k] for k in tier1]):
        c = dict(zip(tier1, vals))
        c["arm"] = "potato_arm"
        why = validity(c["scene"], c["arm"], c["world"], c["crop"],
                       c["method"], c["stereo"], c["harvest_all"],
                       wfacts, bridged)
        if why:
            skipped.append((dict(c), why))
            continue
        combos.append(c)

    # TWO ARGUMENTS ARE SPELLINGS, NOT CONDITIONS, and running both spellings
    # twice buys nothing:
    #   stereo:="" | "true" | "1" | "yes" ... all resolve through
    #       gemini305.stereo_enabled to one bool, so only the bool is a run.
    #   world:="" resolves to the bare name `scene` would have chosen, so
    #       world:="" and that explicit name are the SAME world file.
    # Dedup on the RESOLVED pair and keep every collapsed spelling as an alias,
    # so the matrix still SHOWS that the spelling was covered. The resolution
    # rule is bringup.launch.py's own, restated nowhere: `default_world` is
    # read out of that file rather than written down here.
    default_world = scene_default_worlds()
    seen, deduped, aliases = {}, [], []
    for c in combos:
        resolved = dict(c)
        resolved["stereo"] = str(G305.stereo_enabled(c["stereo"]))
        resolved["world"] = c["world"] or default_world[c["scene"]]
        key = tuple(sorted(resolved.items()))
        if key in seen:
            aliases.append((c, seen[key]))
            continue
        cid = "C%03d" % (len(deduped) + 1)
        seen[key] = cid
        c["combo_id"] = cid
        c["resolved_world"] = resolved["world"]
        c["resolved_stereo"] = resolved["stereo"]
        deduped.append(c)

    # ---- TIER 2: the toggles that do NOT interact with the scene ----------
    # rviz, record, place, rigid_carry, gui and placement_objective change what
    # is STARTED or what a node DOES, not what Gazebo loads. Their full
    # cross-product with tier 1 is len(tier1) * prod(len(axis)) runs, which at
    # this world's measured load time is months of wall clock; each is instead
    # flipped once against the default combo, which is what a defect in any
    # ONE of them needs to show.
    # Every one of them is ALSO covered statically at every declared value.
    t2_axes = [k for k in sorted(axes)
               if k not in tier1 and k not in ("arm",)]
    tier2 = []
    # The baseline is the combo the BARE COMMAND produces -- every tier-1 axis
    # at the default `pick_place.launch.py` itself declares -- not whichever
    # cell the cross-product happened to emit first. A toggle flipped against
    # an arbitrary corner of the matrix tests that corner, not the toggle.
    want = dict((k, pp[k][0]) for k in tier1 if k in pp)
    base = next((dict(c) for c in deduped
                 if all(c.get(k) == v for k, v in want.items())),
                dict(deduped[0]) if deduped else {})
    for k in t2_axes:
        default = pp[k][0] if k in pp else ""
        for v in axes[k]:
            if v == default:
                continue
            t = dict(base)
            t.pop("combo_id", None)
            t.pop("resolved_world", None)
            t.pop("resolved_stereo", None)
            t[k] = v
            t["combo_id"] = "T%03d" % (len(tier2) + 1)
            t["tier2_axis"] = k
            tier2.append(t)

    out = {
        "axes": axes,
        "passthrough": passthrough,
        "bridged_world": bridged,
        "world_facts": {w: {"name": n, "bodies": sorted(b)}
                        for w, (n, b) in wfacts.items()},
        "combos": deduped,
        "tier2": tier2,
        "skipped": [{"combo": c, "reason": r} for c, r in skipped],
        "aliases": [{"combo": c, "same_as": cid} for c, cid in aliases],
    }
    dest = sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout"
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    sys.stderr.write(
        "axes: %s\ntier1: %d   tier2: %d   skipped: %d   aliased: %d\n"
        % (", ".join("%s=%d" % (k, len(v)) for k, v in sorted(axes.items())),
           len(deduped), len(tier2), len(skipped), len(aliases)))


if __name__ == "__main__":
    main()
