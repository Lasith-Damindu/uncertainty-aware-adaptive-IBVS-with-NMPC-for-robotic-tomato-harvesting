#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_detach_acceptance.py -- Phase 2 acceptance: a scripted pull on ONE fruit
separates that fruit and only that fruit, it falls under gravity, and the rest
of the truss stays attached.

It asserts all four of those, not just the first, because the interesting
failure is not "nothing detached" -- it is "everything detached". the development notes
records why that is the likely failure: DetachableJoint derives its default
topic names from the CHILD model, so fruit sharing a topic all drop together.
A test that only checked the pulled fruit would pass while the crop fell off.

THE PULL IS A BENDING MOMENT, NOT A FORCE, AND THAT IS A MEASURED RESULT.
A straight pull cannot detach a fruit at any magnitude. The pedicel is a 2-DOF
pendulum in series with the knuckle, so it swings until it lines up with
whatever force you apply, and once aligned the perpendicular lever -- the only
thing that makes a moment -- has gone. MEASURED on the bench scene, cocktail,
Mb = 0.0527 Nm:

    applied                 |M| at the knuckle
    force  3 N              0.0112 Nm
    force 10 N              0.0110 Nm
    force 30 N              0.0068 Nm     <- LOWER than at 3 N
    torque 0.10 Nm          0.0641 Nm     <- over threshold

The moment saturates around 0.011 Nm and then FALLS as the chain aligns
better. That is not a modelling artefact, it is why a real harvester twists or
bends rather than yanking, and it is what the YAML means by "Commercial TOV
harvest twists; cherry harvest snaps in bending". A gripper that holds a fruit
and rotates it applies exactly this torque.

Run against a world written by make_detachable_sdf.py. The server must already
be up; this does not start or stop it. The detach decision is made by
detach_supervisor.py, run here as a subprocess, so this exercises the whole
path rather than publishing the detach itself.

    ./test_detach_acceptance.py --annotations bench_annotations.json \\
        --world tomato_plantation --fruit p00_t00_f00
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detach_supervisor import (read_joint_angles, publish_detach,  # noqa: E402
                               load_fruit, _run)


def all_poses(world):
    """{entity name: (x, y, z)} for the whole world, in ONE subscription.

    Deliberately not one call per entity. Each `ign topic -e -n 1` is a
    process, and a 1270-fruit scene asked before and after would be 2540 of
    them -- minutes of subprocess churn, on a container whose init never reaps.
    One sample already carries every entity, so this reads it once.

    pose/info carries everything; dynamic_pose/info carries only what moves,
    and is merged on top because it is the faster-updating of the two and a
    falling fruit is exactly what it is for.
    """
    out = {}
    for topic in ("/world/%s/pose/info" % world,
                  "/world/%s/dynamic_pose/info" % world):
        ok, txt = _run(["topic", "-e", "-t", topic, "-n", "1"], 10.0)
        if not ok or not txt:
            continue
        for blk in txt.split("pose {"):
            nm = re.search(r'name:\s*"([^"]+)"', blk)
            pos = re.search(r"position\s*\{(.*?)\}", blk, re.S)
            if not nm or not pos:
                continue
            body = pos.group(1)
            vals = {}
            for ax in "xyz":
                m = re.search(r"\b%s:\s*(-?[0-9.eE+-]+)" % ax, body)
                vals[ax] = float(m.group(1)) if m else 0.0
            out[nm.group(1)] = (vals["x"], vals["y"], vals["z"])
    return out


def clear_wrench(world, link, repeats=2):
    msg = 'name: "%s" type: LINK' % link
    for _ in range(repeats):
        ok, _o = _run(["topic", "-t", "/world/%s/wrench/clear" % world,
                       "-m", "ignition.msgs.Entity", "-p", msg], 6.0)
        if not ok:
            return False
        time.sleep(0.05)
    return True


def apply_wrench(world, link, force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0)):
    msg = ('entity {name: "%s" type: LINK} '
           'wrench {force {x: %.6f y: %.6f z: %.6f} '
           'torque {x: %.6f y: %.6f z: %.6f}}'
           % (link, force[0], force[1], force[2],
              torque[0], torque[1], torque[2]))
    ok, _o = _run(["topic", "-t", "/world/%s/wrench/persistent" % world,
                   "-m", "ignition.msgs.EntityWrench", "-p", msg], 6.0)
    return ok


def run_supervisor_until_detach(annotations, world, model, on_detach,
                                tries=12):
    """Poll the real supervisor until it detaches something, then stop.

    Deliberately a loop of `--once` calls rather than one long-running
    supervisor, so the caller gets control back THE MOMENT a detach happens and
    can drop the wrench.

    THE WRENCH MUST COME OFF AS THE FRUIT COMES OFF. A persistent wrench is
    held until cleared, and it does not care that the body it is pushing is no
    longer attached to anything. MEASURED: leaving 0.15 Nm on for the rest of
    an 8 s supervisor window spun the freed fruit -- 0.035 kg, inertia ~1e-5
    kg m^2, so ~1.5e4 rad/s^2 -- until its AABB left the range ODE's broadphase
    can represent and the server aborted with
      ODE INTERNAL ERROR 1: assertion "aabbBound >= dMinIntExact ..."
    This is not an artefact of the test rig. Any harvesting controller that
    keeps squeezing or twisting after the abscission zone parts will do the
    same thing to its own run.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "detach_supervisor.py"),
           "--annotations", annotations, "--world", world,
           "--model", model, "--once"]
    log = []
    for _ in range(tries):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=30)
            out = p.stdout or ""
        except subprocess.TimeoutExpired:
            out = ""
        log.append(out)
        if "DETACH" in out:
            on_detach()
            break
    return "\n".join(log)


def moment_of(fruit, angles):
    tx = angles.get(fruit["jx"]) or 0.0
    ty = angles.get(fruit["jy"]) or 0.0
    theta = math.hypot(tx, ty)
    return fruit["k"] * theta, theta


def main():
    try:
        return _main()
    finally:
        # THE WRENCH MUST COME OFF EVEN IF THIS DIES. A persistent wrench is
        # held until it is cleared -- silence means "keep pushing", and a zero
        # wrench does not release one. MEASURED the hard way: this test was
        # interrupted between applying 0.15 Nm and clearing it, the torque kept
        # spinning the now-detached free-floating fruit, and ODE's broadphase
        # aborted the server with
        #   ODE INTERNAL ERROR 1: assertion "aabbBound >= dMinIntExact ..."
        # i.e. the fruit had been accelerated off the edge of the representable
        # world. The crash looked like a physics problem with the split scene
        # and was nothing of the kind.
        if _PENDING:
            w, lk = _PENDING[0]
            clear_wrench(w, lk, repeats=3)


_PENDING = []


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--world", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--fruit", default="",
                    help="fruit id to pull (default: the first one)")
    ap.add_argument("--torque", type=float, default=0.15,
                    help="bending moment applied to the fruit about +y, Nm. "
                         "This is the action that detaches; see the module "
                         "docstring for why a straight pull cannot.")
    ap.add_argument("--force", type=float, default=0.0,
                    help="additional straight pull along +x, newtons. Left at "
                         "0 by default: MEASURED, it saturates the knuckle at "
                         "~0.011 Nm and cannot reach any cultivar's threshold.")
    ap.add_argument("--supervisor-seconds", type=float, default=8.0,
                    help="how long to let detach_supervisor.py watch")
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--fall", type=float, default=3.0,
                    help="seconds to watch the detached fruit fall")
    ap.add_argument("--min-drop", type=float, default=0.05,
                    help="metres the pulled fruit must fall to count as "
                         "having come off under gravity")
    ap.add_argument("--load-link", default="pedicel",
                    choices=["pedicel", "fruit"],
                    help="which link the bending moment is applied to. "
                         "'pedicel' (default) loads the distal pedicel stub, "
                         "which stays attached to the plant after the fruit "
                         "separates, so the reaction path stays bounded. "
                         "'fruit' loads the fruit core directly and WILL "
                         "destroy the run -- see below.")
    args = ap.parse_args()

    model_name, fruit = load_fruit(args.annotations)
    world = args.world or model_name
    model = args.model or model_name
    by_id = {f["id"]: f for f in fruit}
    target_id = args.fruit or fruit[0]["id"]
    if target_id not in by_id:
        sys.exit("unknown fruit '%s'" % target_id)
    target = by_id[target_id]
    others = [f for f in fruit if f["id"] != target_id]

    with open(args.annotations) as fh:
        ann = {f["id"]: f for f in json.load(fh)["fruit"]}
    core = ann[target_id]["core_link"]
    # WHERE THE BENDING MOMENT IS APPLIED, AND WHY IT IS NOT THE FRUIT.
    # A persistent wrench is held until cleared and does not care that its
    # body just became unconstrained. MEASURED, applying 0.15 Nm to the fruit
    # core: the instant the abscission zone parts, that torque is acting on a
    # free 0.035 kg body with inertia ~1e-5 kg m^2, i.e. ~1.5e4 rad/s^2. Within
    # a couple of seconds its AABB leaves the range ODE's broadphase can
    # represent and the SERVER ABORTS:
    #   ODE INTERNAL ERROR 1: assertion "aabbBound >= dMinIntExact ..."
    # That happened on three consecutive runs and looked like a physics problem
    # with the split scene; it is not. It is an unconstrained body with a pure
    # torque on it, which is what a wrench-as-gripper becomes once the fruit is
    # free. A real gripper is a constrained body and does not do this.
    #
    # Loading the distal pedicel stub instead puts the SAME moment through the
    # knuckle -- it is the link immediately distal to the abscission joints --
    # while leaving the loaded body attached to the plant afterwards, so the
    # reaction path stays bounded and the run survives its own success.
    load_link = (target_id + "_ped2") if args.load_link == "pedicel" else core

    print("=" * 72)
    print("PHASE 2 ACCEPTANCE -- scripted pull on one fruit")
    print("=" * 72)
    print("world       : %s" % world)
    print("target      : %s   core link %s" % (target_id, core))
    print("loaded link : %s" % load_link)
    print("threshold   : Mb = %.4f Nm   k = %.4f Nm/rad"
          % (target["Mb"], target["k"]))
    print("action      : %.3f Nm bending about +y%s"
          % (args.torque,
             (", plus %.2f N along +x" % args.force) if args.force else ""))
    print("-" * 72)

    fail = []

    # Same as the supervisor: after a plant split the joints live in per-plant
    # models, so read from whichever model actually owns them.
    js_models = sorted(set(f["js_model"] or model for f in fruit))

    def angles():
        a = {}
        for mn in js_models:
            a.update(read_joint_angles(world, mn))
        return a

    a0 = angles()
    if not a0:
        sys.exit("no joint_state on any of %s under /world/%s/model/<m>/"
                 "joint_state -- is the server up?"
                 % (", ".join(js_models), world))
    m0, th0 = moment_of(target, a0)
    poses0 = all_poses(world)
    z_before = {}
    for f in fruit:
        p = poses0.get(f["model"] or ("fruit_" + f["id"]))
        if p:
            z_before[f["id"]] = p[2]
    print("at rest     : |M|=%.4f Nm (theta=%.3f rad), %d/%d fruit located"
          % (m0, th0, len(z_before), len(fruit)))

    # ---- pull -----------------------------------------------------------
    # Clear first: persistent wrenches ACCUMULATE, they do not replace.
    clear_wrench(world, load_link)
    _PENDING.append((world, load_link))
    if not apply_wrench(world, load_link, (args.force, 0.0, 0.0),
                        (0.0, args.torque, 0.0)):
        sys.exit("could not publish the wrench")
    time.sleep(args.settle)

    a1 = angles()
    m1, th1 = moment_of(target, a1)
    print("under load  : |M|=%.4f Nm (theta=%.3f rad) vs Mb=%.4f Nm  -> %s"
          % (m1, th1, target["Mb"],
             "OVER threshold" if m1 > target["Mb"] else "under threshold"))
    if m1 <= target["Mb"]:
        fail.append("the applied load did not drive the knuckle past its "
                    "detach moment (|M|=%.4f <= Mb=%.4f); raise --torque"
                    % (m1, target["Mb"]))

    # ---- let the supervisor decide --------------------------------------
    print("-" * 72)
    print("running detach_supervisor.py until it fires ...")
    out = run_supervisor_until_detach(
        args.annotations, world, model,
        on_detach=lambda: clear_wrench(world, load_link, repeats=3))
    for line in (out or "").splitlines():
        if "DETACH" in line or "published" in line or "FAILED" in line:
            print("  | %s" % line)
    if ("%s: DETACH" % target_id) not in (out or ""):
        fail.append("supervisor did not report a detach for %s" % target_id)
    fired = set(re.findall(r"^(\S+): DETACH", out or "", re.M))
    if fired - {target_id}:
        fail.append("supervisor fired on fruit it should not have: %s"
                    % ", ".join(sorted(fired - {target_id})))

    clear_wrench(world, load_link, repeats=3)
    time.sleep(args.fall)

    # ---- verify ---------------------------------------------------------
    print("-" * 72)
    poses1 = all_poses(world)
    z_after = {}
    for f in fruit:
        p = poses1.get(f["model"] or ("fruit_" + f["id"]))
        if p:
            z_after[f["id"]] = p[2]

    drop = None
    if target_id in z_before and target_id in z_after:
        drop = z_before[target_id] - z_after[target_id]
        print("target %s: z %.4f -> %.4f   fell %.4f m"
              % (target_id, z_before[target_id], z_after[target_id], drop))
        if drop < args.min_drop:
            fail.append("target fell only %.4f m (< %.3f m): it did not come "
                        "off under gravity" % (drop, args.min_drop))
    else:
        fail.append("could not locate the target fruit before and after")

    moved = []
    for f in others:
        i = f["id"]
        if i in z_before and i in z_after:
            d = z_before[i] - z_after[i]
            if d > args.min_drop:
                moved.append((i, d))
    print("other fruit : %d checked, %d moved more than %.3f m"
          % (len(others), len(moved), args.min_drop))
    for i, d in moved[:8]:
        print("    %s fell %.4f m  <-- SHOULD NOT HAVE" % (i, d))
    if moved:
        fail.append("%d fruit other than the target came off -- detach topics "
                    "are not per-fruit" % len(moved))

    print("=" * 72)
    if fail:
        for f in fail:
            print("FAIL  %s" % f)
        print("=" * 72)
        return 1
    print("PASS  %s detached and fell %.3f m; the other %d stayed attached"
          % (target_id, drop, len(others)))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
