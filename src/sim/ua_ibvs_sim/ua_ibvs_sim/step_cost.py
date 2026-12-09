#!/usr/bin/env python3
"""Machine-independent cost of a scene change.

    ros2 run ua_ibvs_sim step_cost <a.sdf> [<b.sdf> ...]
    ros2 run ua_ibvs_sim step_cost --world worlds/harvest_bench.world

WHY THIS REPLACED THE RTF FLOOR
-------------------------------
The workspace used to gate scene changes on real-time factor: `make_aoc_plant.py`
speaks of "a world whose floor is 0.10", `crop_model_refs.md` section 6 sets a
-15% RTF budget, and `check_sim` asserted `RTF > 0.05`. **None of those can be
measured trustworthily on this machine.** `jetson_clocks` is not installed in
this container, the governor stays at `schedutil` (CPU min 1190400 != max
2265600), and the development notes records two runs of an IDENTICAL configuration returning
RTF **0.1140** and **0.0812** -- a 40% spread, wider than most effects worth
measuring. A gate that cannot distinguish a 40% regression from noise is not a
gate.

So the policy is now:

  * SIM-TIME quantities are what results are reported in. Settle time,
    convergence time, oscillation frequency, occlusion over sim time. They do
    not depend on machine speed.
  * WALL CLOCK and RTF are used ONLY to budget how many runs fit in a session,
    and are never quoted in a result.
  * The cost of a CHANGE is reported through the proxies below, which are
    counted off the model files and are identical on any machine.

WHAT IS COUNTED, AND WHY EACH ONE
---------------------------------
PHYSICS, per solver step:
  collision shapes   what DART broad-phases every step. The dominant scaling
                     term, and the one a scene change usually moves.
  links / joints     bodies and constraints in the island.
  dof                revolute + prismatic joints. Fixed joints are lumped by
                     sdformat and cost nothing.
  solver iterations  from the world's <solver>; multiplies constraint cost.
  steps per sim s    1 / max_step_size. Constant unless the world changes it,
                     but it is the multiplier on everything above, so it is
                     reported rather than assumed.

RENDER, per camera frame:
  draw calls         one per visual. Instanced meshes still cost a call each.
  triangles/vertices summed over visuals; meshes are counted from the asset,
                     primitives are counted separately because their
                     tessellation is the renderer's choice, not the model's.

SENSORS, per sim second -- the term a CAMERA change moves:
  camera views       one per camera-type <sensor>. Each is a full scene render
                     (every draw call above, again) at its own update_rate. An
                     rgbd_camera is ONE view with two outputs (colour + depth).
  view renders/s     sum of update_rate over views: how many times per sim
                     second the scene is drawn for sensors. Multiply by the
                     WORLD's draw calls for the render load; the robot file
                     alone carries few visuals.
  output Mpx/s       width x height x update_rate summed over image OUTPUTS
                     (rgbd counts twice): what the bridge has to carry.

A change that moves only the render columns costs nothing per solver step, and
saying so is more useful than an RTF number this machine cannot produce.
"""
import argparse
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET


def _mesh_counts(path):
    """(triangles, vertices) for an .obj, .dae or .stl asset. (0, 0) if unreadable."""
    if not path or not os.path.exists(path):
        return 0, 0
    if path.endswith(".obj"):
        v = t = 0
        for line in open(path):
            if line.startswith("v "):
                v += 1
            elif line.startswith("f "):
                t += max(0, len(line.split()) - 3)      # fan-triangulate
        return t, v
    if path.endswith(".dae"):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            return 0, 0
        tag = lambda e: e.tag.split("}")[-1]            # noqa: E731
        t = v = 0
        for e in root.iter():
            if tag(e) == "triangles":
                t += int(e.get("count") or 0)
            elif tag(e) == "float_array" and "positions-array" in (e.get("id") or ""):
                v += int(e.get("count") or 0) // 3
        return t, v
    if path.lower().endswith(".stl"):
        # Binary STL: 80-byte header, uint32 triangle count, 50 bytes each.
        # ASCII STL starts with "solid" and has one "facet" per triangle.
        # Vertices are reported UNSHARED (3 per triangle), which is what the
        # format stores and what the renderer uploads without an index.
        with open(path, "rb") as fh:
            data = fh.read()
        if len(data) >= 84:
            n = struct.unpack("<I", data[80:84])[0]
            if 84 + 50 * n == len(data):
                return n, 3 * n
        t = data.count(b"facet normal")
        return t, 3 * t
    return 0, 0


def _resolve(uri, model_dir, search):
    rel = uri.split("://", 1)[-1]
    cands = [os.path.join(model_dir, rel.split("/", 1)[-1]),
             os.path.join(model_dir, os.path.basename(rel))]
    for s in search:
        cands.append(os.path.join(s, rel))
    return next((c for c in cands if os.path.exists(c)), None)


# Image outputs per camera-type sensor. An rgbd_camera renders one view and
# emits colour AND depth from it.
_CAMERA_OUTPUTS = {"camera": 1, "depth_camera": 1, "rgbd_camera": 2,
                   "depth": 1, "thermal_camera": 1, "segmentation_camera": 1}


def cost(path, search=()):
    """Count the machine-independent cost proxies of one SDF file."""
    txt = re.sub(r"<!--.*?-->", "", open(path).read(), flags=re.S)
    root = ET.fromstring(txt)
    mdir = os.path.dirname(os.path.abspath(path))
    c = dict(file=os.path.basename(path)[:22], links=0, joints=0, dof=0,
             collisions=0, col_mesh=0, visuals=0, vis_mesh=0, vis_prim=0,
             tris=0, verts=0, solver_iters=None, step_s=None,
             cam_views=0, cam_outputs=0, view_hz=0.0, out_mpx_s=0.0)
    for w in root.iter("world"):
        it = w.find("physics/dart/solver/solver_iterations")
        if it is None:
            it = w.find("physics/ode/solver/iters")
        if it is not None:
            c["solver_iters"] = int(float(it.text))
        st = w.find("physics/max_step_size")
        if st is not None:
            c["step_s"] = float(st.text)
    for link in root.iter("link"):
        c["links"] += 1
        for g in link.findall("collision"):
            c["collisions"] += 1
            if g.find("geometry/mesh") is not None:
                c["col_mesh"] += 1
        for g in link.findall("visual"):
            c["visuals"] += 1
            me = g.find("geometry/mesh")
            if me is None:
                c["vis_prim"] += 1
                continue
            c["vis_mesh"] += 1
            t, v = _mesh_counts(_resolve(me.find("uri").text, mdir, search))
            c["tris"] += t
            c["verts"] += v
    for sen in root.iter("sensor"):
        kind = sen.get("type") or ""
        if kind not in _CAMERA_OUTPUTS:
            continue
        rate = float(sen.findtext("update_rate") or 0.0)
        w = float(sen.findtext("camera/image/width") or 0.0)
        h = float(sen.findtext("camera/image/height") or 0.0)
        c["cam_views"] += 1
        c["cam_outputs"] += _CAMERA_OUTPUTS[kind]
        c["view_hz"] += rate
        c["out_mpx_s"] += _CAMERA_OUTPUTS[kind] * w * h * rate / 1e6
    for j in root.iter("joint"):
        c["joints"] += 1
        if (j.get("type") or "") in ("revolute", "prismatic", "revolute2",
                                     "universal", "ball", "continuous"):
            c["dof"] += 1
    return c


ROWS = [("collision shapes", "collisions", "physics"),
        ("  of which mesh", "col_mesh", "physics"),
        ("links", "links", "physics"),
        ("joints", "joints", "physics"),
        ("moving DOF", "dof", "physics"),
        ("draw calls (visuals)", "visuals", "render"),
        ("  mesh visuals", "vis_mesh", "render"),
        ("  primitive visuals", "vis_prim", "render"),
        ("mesh triangles", "tris", "render"),
        ("mesh vertices", "verts", "render"),
        ("camera views", "cam_views", "sensors"),
        ("  image outputs", "cam_outputs", "sensors"),
        ("view renders / sim s", "view_hz", "sensors"),
        ("output Mpx / sim s", "out_mpx_s", "sensors")]


def report(costs):
    w = max(16, min(26, max(len(c["file"]) for c in costs) + 2))
    print("%-24s" % "file" + "".join("%*s" % (w, c["file"]) for c in costs)
          + ("%14s" % "delta" if len(costs) == 2 else ""))
    last = None
    for label, key, group in ROWS:
        if group != last:
            print("-- %s %s" % (group.upper(),
                  "-" * max(4, 24 + w * len(costs) + (14 if len(costs) == 2 else 0)
                            - len(group) - 4)))
            last = group
        isf = any(isinstance(c[key], float) for c in costs)
        cell = "%*.2f" if isf else "%*d"
        line = "%-24s" % label + "".join(cell % (w, c[key]) for c in costs)
        if len(costs) == 2:
            a, b = costs[0][key], costs[1][key]
            d = b - a
            dd = ("%+.2f" if isf else "%+d") % d
            line += "%14s" % ("%s (%+.1f%%)" % (dd, 100.0 * d / a) if a else dd)
        print(line)
    for c in costs:
        if c["step_s"]:
            print("\n%s: %.0f solver steps per sim second (max_step_size %.4f s)%s"
                  % (c["file"], 1.0 / c["step_s"], c["step_s"],
                     ", %d solver iterations" % c["solver_iters"]
                     if c["solver_iters"] else ""))
    print("\nNo RTF or wall-clock figure is quoted: this machine cannot produce a "
          "trustworthy one\n(no jetson_clocks; an identical configuration measured "
          "0.1140 and 0.0812).")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="SDF model or world files to count")
    ap.add_argument("--search", action="append", default=[],
                    help="extra directory to resolve model:// mesh URIs against")
    a = ap.parse_args(argv)
    report([cost(f, a.search) for f in a.files])
    return 0


if __name__ == "__main__":
    sys.exit(main())
