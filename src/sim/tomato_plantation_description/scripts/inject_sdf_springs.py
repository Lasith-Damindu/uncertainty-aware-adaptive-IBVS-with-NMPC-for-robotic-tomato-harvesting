#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inject_sdf_springs.py -- guarantee the fruit actually deforms.

THE PROBLEM
-----------
URDF has no concept of a joint spring. It has <dynamics damping="" friction=""/>
and nothing else. Without a spring, every prismatic joint in the shell is a
free slider: the "deformable" tomato collapses into a puddle on the first
timestep. Damping alone only slows the collapse.

The generator emits the stiffness as

    <gazebo reference="JOINT"><springStiffness>..</springStiffness></gazebo>

which the urdf->sdf converter is SUPPOSED to copy into the SDF joint. Whether
it does depends on your Gazebo/sdformat version, and the failure is silent --
you get a model that loads fine and behaves like jelly.

WHAT THIS DOES
--------------
Reads the stiffness map out of the URDF's <gazebo> blocks, converts the URDF
to SDF, and writes the values directly into each joint's
<axis><dynamics><spring_stiffness>, which every sdformat version honours.
Use the SDF as the model you spawn.

CHECK FIRST (this tells you whether you need this script at all):
    gz sdf -p model.urdf | grep -c spring_stiffness      # Gazebo Classic 11
    ign sdf -p model.urdf | grep -c spring_stiffness     # Ignition / gz-sim
A count of 0 means the tags were dropped and you need this script.

USAGE
    ./inject_sdf_springs.py model.urdf -o model.sdf
    ./inject_sdf_springs.py model.urdf --sdf already_converted.sdf -o out.sdf
"""

import argparse
import os
import subprocess
import sys
import xml.etree.ElementTree as ET


def stiffness_map(urdf_path):
    """joint name -> (stiffness, reference) from the URDF <gazebo> blocks."""
    root = ET.parse(urdf_path).getroot()
    out = {}
    for g in root.findall("gazebo"):
        ref = g.get("reference")
        if not ref:
            continue
        k = g.find("springStiffness")
        if k is None or k.text is None:
            continue
        r = g.find("springReference")
        out[ref] = (float(k.text), float(r.text) if r is not None
                    and r.text else 0.0)
    return out


def to_sdf(urdf_path):
    for exe in ("gz", "ign"):
        try:
            p = subprocess.run([exe, "sdf", "-p", urdf_path],
                               capture_output=True, text=True)
            if p.returncode == 0 and "<sdf" in p.stdout:
                return p.stdout
        except (OSError, subprocess.SubprocessError):
            continue
    sys.exit("Could not convert URDF to SDF: neither 'gz sdf -p' nor\n"
             "'ign sdf -p' worked. Convert it yourself and pass --sdf.")


def inject(sdf_text, kmap):
    root = ET.fromstring(sdf_text)
    hit = miss = 0
    for j in root.iter("joint"):
        name = j.get("name")
        if name not in kmap:
            continue
        k, ref = kmap[name]
        axis = j.find("axis")
        if axis is None:
            axis = ET.SubElement(j, "axis")
        dyn = axis.find("dynamics")
        if dyn is None:
            dyn = ET.SubElement(axis, "dynamics")
        for tag, val in (("spring_stiffness", k), ("spring_reference", ref)):
            e = dyn.find(tag)
            if e is None:
                e = ET.SubElement(dyn, tag)
            e.text = repr(val)
        hit += 1
    miss = len(kmap) - hit
    return ET.tostring(root, encoding="unicode"), hit, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urdf")
    ap.add_argument("--sdf", default="",
                    help="pre-converted SDF; skips calling gz/ign")
    ap.add_argument("-o", "--out", default="")
    args = ap.parse_args()

    kmap = stiffness_map(args.urdf)
    if not kmap:
        sys.exit("No <springStiffness> tags found in %s -- is this a "
                 "generated plantation URDF?" % args.urdf)

    if args.sdf:
        with open(args.sdf) as fh:
            sdf_text = fh.read()
    else:
        sdf_text = to_sdf(args.urdf)

    out_text, hit, miss = inject(sdf_text, kmap)
    out = args.out or (os.path.splitext(args.urdf)[0] + "_springs.sdf")
    with open(out, "w") as fh:
        fh.write('<?xml version="1.0"?>\n' + out_text + "\n")

    print("springs in URDF : %d" % len(kmap))
    print("injected in SDF : %d" % hit)
    if miss:
        print("NOT FOUND       : %d  (joint names differ between URDF and "
              "SDF -- likely fixed-joint lumping)" % miss)
    print("wrote           : %s" % out)


if __name__ == "__main__":
    main()
