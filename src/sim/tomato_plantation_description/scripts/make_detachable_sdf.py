#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_detachable_sdf.py -- turn a --sim-backend gz URDF into a spawnable world
whose fruit can actually come off.

WHY THIS SCRIPT HAS TO EXIST
----------------------------
Gazebo's DetachableJoint does not break an existing joint. It CREATES a joint
between a link in its own model and a link in ANOTHER model, and detaching
removes the joint it made. Two consequences, both structural:

  * the fruit must be its own <model>, and
  * the fruit must NOT also be joined to the pedicel by an ordinary joint,
    or removing the plugin's joint leaves the ordinary one holding it on.

Neither is expressible in URDF. A URDF is exactly one model and must be a
single connected tree -- `validate_urdf.py` enforces both, correctly. So the
generator emits a URDF that is still a valid tree (fruit attached by a fixed
`_attach` joint, plus a DetachableJoint plugin per fruit), and this script
performs the one transformation URDF cannot express: promote each fruit to a
top-level model and delete the joint that was holding it.

THE LUMPING TRAP
----------------
sdformat's URDF parser folds a fixed joint's child into its parent. MEASURED on
the bench scene: 250 URDF links became 127 SDF links and no `*_core` link
existed at all -- every fruit had been absorbed into its pedicel. The generator
therefore tags each `_attach` joint with <preserveFixedJoint>. Of the two tags
sdformat offers only that one is correct: <disableFixedJointLumping> also keeps
the link, but rewrites the joint as REVOLUTE, silently adding a DOF per fruit.
This script checks the tag took effect and refuses to write a file if it did
not, because the failure is otherwise silent -- you get a world that loads,
runs, and cannot drop a tomato.

WHY A WORLD AND NOT A MODEL FILE
--------------------------------
MEASURED: `ign sdf -k` on a file with two top-level models says "Root object
can only contain one model. Using the first one found". A plant plus N fruit is
N+1 models, so the only single-file container for them is a <world>. Use
--split-dir as well if you spawn models one at a time through
/world/<w>/create instead.

USAGE
    ./make_detachable_sdf.py plant.urdf -o plant_detachable.sdf
    ./make_detachable_sdf.py plant.urdf -o out.sdf --split-dir models/
    ./make_detachable_sdf.py plant.urdf --annotations plant_annotations.json \
        -o out.sdf --update-annotations
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

# The generator names every plant's root link "p<NN>_root" and mounts it on the
# greenhouse with "p<NN>_mount". That naming is the only handle on where one
# plant ends and the next begins, so it is matched in one place.
PLANT_ROOT_RE = re.compile(r"^(p\d+)_root$")


# ---------------------------------------------------------------------------
# rigid-body transforms (stdlib only, on purpose -- see the package README)
# ---------------------------------------------------------------------------
def rpy_to_matrix(r, p, y):
    """R = Rz(yaw) * Ry(pitch) * Rx(roll), the URDF/SDF convention."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def matrix_to_rpy(m):
    """Inverse of rpy_to_matrix. Handles the pitch = +/-90 deg gimbal case."""
    sp = -m[2][0]
    sp = max(-1.0, min(1.0, sp))
    p = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-9:          # gimbal lock: roll and yaw merge
        return math.atan2(-m[1][2], m[1][1]), p, 0.0
    return math.atan2(m[2][1], m[2][2]), p, math.atan2(m[1][0], m[0][0])


def compose(a, b):
    """Compose two (xyz, R) transforms: the pose of b expressed in a's parent."""
    (ax, aR), (bx, bR) = a, b
    x = [ax[i] + sum(aR[i][k] * bx[k] for k in range(3)) for i in range(3)]
    R = [[sum(aR[i][k] * bR[k][j] for k in range(3)) for j in range(3)]
         for i in range(3)]
    return (x, R)


IDENTITY = ([0.0, 0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------
# URDF forward kinematics
# ---------------------------------------------------------------------------
def urdf_link_poses(urdf_path):
    """Pose of every link in the URDF's root frame, at zero configuration.

    Zero configuration is the right frame to spawn a fruit in: the plant is
    spawned in it too, so the DetachableJoint forms its fixed joint at exactly
    the relative pose the generator designed. The scene then settles under
    gravity with the fruit already attached.
    """
    root = ET.parse(urdf_path).getroot()
    joints = []
    for j in root.findall("joint"):
        pe, ce = j.find("parent"), j.find("child")
        if pe is None or ce is None:
            continue
        o = j.find("origin")
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        if o is not None:
            if o.get("xyz"):
                xyz = [float(v) for v in o.get("xyz").split()]
            if o.get("rpy"):
                rpy = [float(v) for v in o.get("rpy").split()]
        joints.append((j.get("name"), pe.get("link"), ce.get("link"),
                       (xyz, rpy_to_matrix(*rpy))))

    children = {}
    has_parent = set()
    for name, p, c, tf in joints:
        children.setdefault(p, []).append((c, tf))
        has_parent.add(c)

    all_links = set(l.get("name") for l in root.findall("link"))
    roots = sorted(all_links - has_parent)
    if len(roots) != 1:
        sys.exit("expected exactly one root link, found %d (%s)"
                 % (len(roots), ", ".join(roots[:5])))

    poses = {roots[0]: IDENTITY}
    stack = [roots[0]]
    while stack:
        cur = stack.pop()
        for child, tf in children.get(cur, []):
            poses[child] = compose(poses[cur], tf)
            stack.append(child)
    return poses


def pose_text(tf):
    xyz, R = tf
    r, p, y = matrix_to_rpy(R)
    return "%.9g %.9g %.9g %.9g %.9g %.9g" % (xyz[0], xyz[1], xyz[2], r, p, y)


# ---------------------------------------------------------------------------
# URDF -> SDF
# ---------------------------------------------------------------------------
def to_sdf(urdf_path):
    """Same two-binary dance as inject_sdf_springs.py, for the same reason."""
    for exe in ("ign", "gz"):
        try:
            p = subprocess.run([exe, "sdf", "-p", urdf_path],
                               capture_output=True, text=True)
            if p.returncode == 0 and "<sdf" in p.stdout:
                return p.stdout
        except (OSError, subprocess.SubprocessError):
            continue
    sys.exit("Could not convert URDF to SDF: neither 'ign sdf -p' nor\n"
             "'gz sdf -p' worked. Convert it yourself and pass --sdf.")


# ---------------------------------------------------------------------------
# the split
# ---------------------------------------------------------------------------
def split_all(model, specs, poses):
    """Perform every subtree split in ONE indexed pass.

    specs is a list of {root, name, cut, anchor}, applied in order, so callers
    must list fruit before the plants that contain them.

    WHY THIS IS BATCHED. The obvious shape -- one function per split, each
    calling model.findall() -- is quadratic, and the scenes are big enough for
    that to matter: plantation_harvest is 5211 links and needs 504 fruit plus
    12 plant splits, and the per-split version had not finished after two
    minutes. Indexing once and walking adjacency makes it linear.

    Returns (new_models, cut_joint_names).
    """
    kids = list(model)
    links, joints, frames = {}, {}, {}
    for el in kids:
        n = el.get("name")
        if el.tag == "link":
            links[n] = el
        elif el.tag == "joint":
            joints[n] = el
        elif el.tag == "frame":
            frames[n] = el

    adj = {}
    for jn, j in joints.items():
        p, c = j.find("parent"), j.find("child")
        if p is not None and c is not None:
            adj.setdefault(p.text, []).append((jn, c.text))

    fr_by_anchor = {}
    for fn, fr in frames.items():
        fr_by_anchor.setdefault(fr.get("attached_to"), []).append(fn)

    taken_links, taken_joints, taken_frames = set(), set(), set()
    cut_joints = set()
    new_models = []

    for spec in specs:
        root = spec["root"]
        if root not in links or root in taken_links:
            continue
        cut = spec.get("cut")

        members, mjoints = {root}, []
        stack = [root]
        while stack:
            cur = stack.pop()
            for jn, ch in adj.get(cur, []):
                if jn == cut or jn in cut_joints or jn in taken_joints:
                    continue
                if ch in members or ch in taken_links:
                    continue
                members.add(ch)
                mjoints.append(jn)
                stack.append(ch)

        # Frames follow the subtree, and they chain (frame -> frame -> joint
        # -> link), so this closes over the set. sdformat synthesises one for
        # every fixed joint it lumps away, so a rigid canopy produces hundreds
        # and leaving them behind fails validation with
        #   attached_to name[...] does not match a ... name in model [...]
        anchors = set(members) | set(mjoints)
        mframes = []
        stack = list(anchors)
        while stack:
            cur = stack.pop()
            for fn in fr_by_anchor.get(cur, []):
                if fn in anchors or fn in taken_frames:
                    continue
                anchors.add(fn)
                mframes.append(fn)
                stack.append(fn)

        new = ET.Element("model", {"name": spec["name"]})
        pose = ET.SubElement(new, "pose")
        pose.text = pose_text(poses[root])

        for name in sorted(members):
            el = links[name]
            if name == root:
                # The root becomes the new model's origin. Its old
                # <pose relative_to="<cut>"> would dangle once that joint goes.
                pe = el.find("pose")
                if pe is None:
                    pe = ET.Element("pose")
                    el.insert(0, pe)
                pe.attrib.pop("relative_to", None)
                pe.text = "0 0 0 0 0 0"
            new.append(el)
        taken_links |= members

        for jn in mjoints:
            new.append(joints[jn])
        taken_joints |= set(mjoints)

        for fn in mframes:
            new.append(frames[fn])
        taken_frames |= set(mframes)

        if cut in joints:
            cut_joints.add(cut)

        if spec.get("anchor"):
            # A plant carried its weight through the mount joint just cut. With
            # nothing holding it the whole plant is a free body and falls
            # through the floor on the first step. The greenhouse structure is
            # pinned the same way -- <parent>world</parent> -- and this keeps
            # the plant fixed in place while still giving it its OWN solver
            # island, which is the entire point of splitting it out.
            aj = ET.SubElement(new, "joint",
                               {"name": spec["name"] + "_anchor",
                                "type": "fixed"})
            ET.SubElement(aj, "parent").text = "world"
            ET.SubElement(aj, "child").text = root

        new_models.append(new)

    # One rebuild of the base model instead of thousands of list removals.
    keep = []
    for el in kids:
        n = el.get("name")
        if el.tag == "link" and n in taken_links:
            continue
        if el.tag == "joint" and (n in taken_joints or n in cut_joints):
            continue
        if el.tag == "frame" and n in taken_frames:
            continue
        keep.append(el)
    model[:] = keep
    return new_models, cut_joints


JOINT_STATE_PLUGIN = "JointStatePublisher"


def redistribute_joint_state(source, models):
    """Give every model that owns joints its own JointStatePublisher.

    The publisher is a MODEL-scope system: it publishes the joints of the model
    it is declared in, on /world/<w>/model/<that model>/joint_state. Splitting
    the plants out moves every joint away from the model the generator put the
    plugin in, so without this it keeps publishing -- an empty message, on the
    old topic, forever. MEASURED: detach_supervisor.py reported "no joint_state
    ... is the server up?" against a world that was running perfectly.

    Returns {model name: True} for the models that ended up with one.
    """
    proto = None
    for p in source.findall("plugin"):
        if JOINT_STATE_PLUGIN in (p.get("name") or ""):
            proto = p
            break
    if proto is None:
        return {}

    def has_joints(m):
        return any(j.get("type") in ("revolute", "prismatic", "continuous")
                   for j in m.findall("joint"))

    out = {}
    for m in models:
        if not has_joints(m):
            continue
        if any(JOINT_STATE_PLUGIN in (p.get("name") or "")
               for p in m.findall("plugin")):
            out[m.get("name")] = True
            continue
        m.append(ET.fromstring(ET.tostring(proto)))
        out[m.get("name")] = True
    if not has_joints(source):
        source.remove(proto)
        out.pop(source.get("name"), None)
    return out


def relocate_plugins(source, models):
    """Move each DetachableJoint plugin to the model that owns its parent_link.

    The plugin has to live in the model containing <parent_link>. Before the
    plants are split they all sit in the one big model and that is trivially
    true; afterwards the pedicel has moved into a plant model and the plugin
    must follow it, or it configures against a link it cannot see and logs
    "not found in model" once at startup and never fires again.
    """
    owner = {}
    for m in models:
        for l in m.findall("link"):
            owner[l.get("name")] = m
    moved = 0
    for p in list(source.findall("plugin")):
        if "DetachableJoint" not in (p.get("name") or ""):
            continue
        pl = p.find("parent_link")
        if pl is None:
            continue
        dest = owner.get(pl.text)
        if dest is not None and dest is not source:
            source.remove(p)
            dest.append(p)
            moved += 1
    return moved


def indent(elem, level=0):
    pad = "\n" + "  " * level
    if len(elem):
        if not (elem.text or "").strip():
            elem.text = pad + "  "
        for c in elem:
            indent(c, level + 1)
        if not (c.tail or "").strip():
            c.tail = pad
    if level and not (elem.tail or "").strip():
        elem.tail = pad


WORLD_PREAMBLE = """  <gravity>0 0 -9.80665</gravity>
  <physics name="default" type="ignored">
    <max_step_size>{step}</max_step_size>
    <real_time_factor>{rtf}</real_time_factor>
  </physics>
  <plugin filename="ignition-gazebo-physics-system"
          name="ignition::gazebo::systems::Physics"/>
  <plugin filename="ignition-gazebo-user-commands-system"
          name="ignition::gazebo::systems::UserCommands"/>
  <plugin filename="ignition-gazebo-scene-broadcaster-system"
          name="ignition::gazebo::systems::SceneBroadcaster"/>
  <plugin filename="ignition-gazebo-contact-system"
          name="ignition::gazebo::systems::Contact"/>
  <!-- Fortress has no /world/<w>/wrench SERVICE (that arrives in Garden).
       What it has is this system, which subscribes to
       /world/<w>/wrench/persistent and re-applies the last value every update.
       Without it a scripted pull publishes into the void and the fruit never
       moves, which reads as "detachment is broken". gz_services.apply_wrench
       is the client. -->
  <plugin filename="ignition-gazebo-apply-link-wrench-system"
          name="ignition::gazebo::systems::ApplyLinkWrench"/>
  <!-- Declared inline, never model://ground_plane: gz-fuel does not inherit
       this container's SOCKS5 proxy, so a Fuel URI hangs the load. Same
       reason worlds/ibvs_bench.world declares its own. See the development notes. -->
  <light type="directional" name="sun">
    <cast_shadows>true</cast_shadows>
    <pose>0 0 10 0 0 0</pose>
    <diffuse>0.8 0.8 0.8 1</diffuse>
    <specular>0.2 0.2 0.2 1</specular>
    <direction>-0.5 0.1 -0.9</direction>
  </light>
  <model name="ground_plane">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
      </collision>
      <visual name="visual">
        <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        <material><ambient>0.8 0.8 0.8 1</ambient><diffuse>0.8 0.8 0.8 1</diffuse></material>
      </visual>
    </link>
  </model>
"""


def main():
    ap = argparse.ArgumentParser(
        description="Promote each fruit to its own model so DetachableJoint "
                    "can drop it.")
    ap.add_argument("urdf")
    ap.add_argument("--annotations", default="",
                    help="annotation sidecar; defaults to "
                         "<urdf stem>_annotations.json")
    ap.add_argument("--sdf", default="",
                    help="pre-converted SDF; skips calling ign/gz")
    ap.add_argument("-o", "--out", default="",
                    help="output world; defaults to <urdf stem>_detachable.sdf")
    ap.add_argument("--split-dir", default="",
                    help="also write one file per model here, for spawning "
                         "individually through /world/<w>/create")
    ap.add_argument("--world-name", default="",
                    help="name of the emitted world (default: the model name)")
    ap.add_argument("--max-step-size", type=float, default=0.001)
    ap.add_argument("--real-time-factor", type=float, default=0.0)
    ap.add_argument("--update-annotations", action="store_true",
                    help="write each fruit's spawn pose back into the "
                         "annotation sidecar")
    ap.add_argument("--monolithic", action="store_true",
                    help="do NOT split anything: emit the converted SDF as one "
                         "model, the way it was before models were split out. "
                         "For launch files that spawn a single "
                         "robot_description and index into it by link name. "
                         "Detachment does not work in this mode -- "
                         "DetachableJoint needs a separate child model -- and "
                         "the script says so if the URDF carries detach "
                         "wiring.")
    ap.add_argument("--no-split-plants", action="store_true",
                    help="split fruit but keep all plants in one model")
    ap.add_argument("--split-fruit-lod", type=int, default=2,
                    help="promote fruit at this LOD or above to their own "
                         "model. Fruit carrying detach wiring are always "
                         "promoted regardless, because detachment requires it.")
    args = ap.parse_args()

    ann_path = args.annotations or (
        os.path.splitext(args.urdf)[0] + "_annotations.json")
    if not os.path.isfile(ann_path):
        sys.exit("annotations not found: %s" % ann_path)
    with open(ann_path) as fh:
        ann = json.load(fh)
    fruit = ann.get("fruit", [])

    # A fruit is splittable only if it hangs on a pedicel. --single-fruit
    # mounts one directly on a post with no abscission zone and no _attach
    # joint, so there is nothing to cut and nothing to detach; those records
    # carry no core_link/attach_joint and are skipped rather than crashed on.
    def splittable(f):
        return "core_link" in f and "attach_joint" in f and "detach_model" in f

    wired = [f for f in fruit if f.get("sim_backend") == "gz" and splittable(f)]
    to_split = [f for f in fruit if splittable(f)
                and (f.get("sim_backend") == "gz"
                     or f.get("lod", 0) >= args.split_fruit_lod)]
    n_unsplittable = len(fruit) - sum(1 for f in fruit if splittable(f))

    poses = urdf_link_poses(args.urdf)

    if args.sdf:
        with open(args.sdf) as fh:
            sdf_text = fh.read()
    else:
        sdf_text = to_sdf(args.urdf)

    root = ET.fromstring(sdf_text)
    model = root.find("model")
    if model is None:
        sys.exit("converted SDF has no <model>")

    n_plugins = sum(1 for p in model.findall("plugin")
                    if "DetachableJoint" in (p.get("name") or ""))

    fruit_models = []
    plant_models = []

    if args.monolithic:
        if n_plugins:
            print("WARNING: --monolithic, but this URDF carries %d "
                  "DetachableJoint plugins.\n"
                  "         They will configure against a <child_model> that "
                  "does not exist and\n"
                  "         no fruit will ever detach. This mode is for launch "
                  "files that only\n"
                  "         need the geometry." % n_plugins)
    else:
        # Guard the lumping trap explicitly. Without <preserveFixedJoint> on
        # the attach joints every core link is folded into its pedicel and the
        # split below silently finds nothing to do.
        present = set(l.get("name") for l in model.findall("link"))
        lumped = [f["id"] for f in to_split if f["core_link"] not in present]
        if lumped:
            sys.exit(
                "%d of %d fruit have no core link in the converted SDF.\n"
                "sdformat lumped them into their pedicels, which happens when "
                "the\n_attach joints are missing <preserveFixedJoint>. "
                "Regenerate with\n"
                "  generate_plantation.py --sim-backend gz\n"
                "(first missing: %s)"
                % (len(lumped), len(to_split), ", ".join(lumped[:4])))

        if wired and n_plugins != len(wired):
            sys.exit("found %d DetachableJoint plugins for %d wired fruit -- "
                     "the URDF and its annotations disagree" % (n_plugins,
                                                               len(wired)))

        # FRUIT FIRST, THEN PLANTS. A fruit sits inside its plant's subtree, so
        # splitting the plant first would carry every fruit along with it and
        # the fruit split would then find nothing. Taking the fruit out first
        # leaves the plant walk to collect exactly the canopy.
        specs = [dict(root=f["core_link"], name=f["detach_model"],
                      cut=f["attach_joint"]) for f in to_split]
        n_fruit_specs = len(specs)

        if not args.no_split_plants:
            for root in sorted(l.get("name") for l in model.findall("link")
                               if PLANT_ROOT_RE.match(l.get("name") or "")):
                pid = PLANT_ROOT_RE.match(root).group(1)
                specs.append(dict(root=root, name="plant_" + pid,
                                  cut="%s_mount" % pid, anchor=True))

        made, _cut = split_all(model, specs, poses)
        by_name = {m.get("name"): m for m in made}
        fruit_models = [by_name[s["name"]] for s in specs[:n_fruit_specs]
                        if s["name"] in by_name]
        plant_models = [by_name[s["name"]] for s in specs[n_fruit_specs:]
                        if s["name"] in by_name]

        if len(fruit_models) != n_fruit_specs:
            sys.exit("only %d of %d fruit could be split out"
                     % (len(fruit_models), n_fruit_specs))

        if args.update_annotations:
            for f in to_split:
                xyz, R = poses[f["core_link"]]
                r, p, y = matrix_to_rpy(R)
                f["spawn_pose_xyz"] = [round(v, 6) for v in xyz]
                f["spawn_pose_rpy"] = [round(v, 6) for v in (r, p, y)]

    all_models = [model] + plant_models + fruit_models
    n_moved = 0
    if not args.monolithic:
        n_moved = relocate_plugins(model, all_models)
        redistribute_joint_state(model, all_models)

        # Record WHICH model publishes each fruit's knuckle angles. Without
        # this the supervisor has to guess, and after a plant split the guess
        # ("the model named in the annotations") is wrong for every fruit.
        owner = {}
        for m in all_models:
            for j in m.findall("joint"):
                owner[j.get("name")] = m.get("name")
        for f in fruit:
            jn = (f.get("abscission_joint") or [None])[0]
            if jn in owner:
                f["joint_state_model"] = owner[jn]

    world_name = args.world_name or model.get("name")
    out = args.out or (os.path.splitext(args.urdf)[0] + "_detachable.sdf")

    world = ET.Element("world", {"name": world_name})
    for m in all_models:
        world.append(m)
    sdf = ET.Element("sdf", {"version": "1.9"})
    sdf.append(world)
    indent(sdf)
    body = ET.tostring(sdf, encoding="unicode")
    # Splice the fixed preamble in after the <world ...> open tag rather than
    # building all of it through ElementTree.
    tag = "<world name=\"%s\">" % world_name
    body = body.replace(tag, tag + "\n" + WORLD_PREAMBLE.format(
        step=args.max_step_size, rtf=args.real_time_factor), 1)

    with open(out, "w") as fh:
        fh.write('<?xml version="1.0" ?>\n' + body + "\n")

    if args.split_dir:
        if not os.path.isdir(args.split_dir):
            os.makedirs(args.split_dir)
        for m in [model] + fruit_models:
            one = ET.Element("sdf", {"version": "1.9"})
            one.append(m)
            indent(one)
            with open(os.path.join(args.split_dir,
                                   m.get("name") + ".sdf"), "w") as fh:
                fh.write('<?xml version="1.0" ?>\n'
                         + ET.tostring(one, encoding="unicode") + "\n")

    if args.update_annotations:
        with open(ann_path, "w") as fh:
            json.dump(ann, fh, indent=2)

    def dof(m):
        return sum(1 for j in m.findall("joint")
                   if j.get("type") in ("revolute", "prismatic", "continuous"))

    print("base model       : %-24s %4d links %5d DOF"
          % (model.get("name"), len(model.findall("link")), dof(model)))
    print("plants promoted  : %d" % len(plant_models))
    print("fruit promoted   : %d%s"
          % (len(fruit_models),
             ("  (%d not splittable: no pedicel to cut)" % n_unsplittable)
             if n_unsplittable else ""))
    print("detach plugins   : %d (%d moved into a plant model)"
          % (n_plugins, n_moved))
    print("models in world  : %d" % len(all_models))
    if all_models:
        worst = max(all_models, key=dof)
        print("largest island   : %-24s %4d links %5d DOF"
              % (worst.get("name"), len(worst.findall("link")), dof(worst)))
    print("wrote            : %s" % out)
    if args.split_dir:
        print("per-model files  : %s (%d)" % (args.split_dir,
                                              len(fruit_models) + 1))
    if args.update_annotations:
        print("spawn poses      : written back to %s" % ann_path)


if __name__ == "__main__":
    main()
