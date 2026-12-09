#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
detach_supervisor.py -- separate a fruit when its abscission zone is overloaded.

WHAT IT WATCHES, AND WHY THAT IS THE WRENCH
-------------------------------------------
The knuckle is a passive torsional spring-damper: no actuator drives it, and
nothing in URDF or SDF breaks a joint at a threshold. Its `effort` limit is
documentation (URDF `effort` clamps ACTUATOR torque, and there is no actuator
here), so something outside the model has to decide when the fruit comes off.

The bending moment carried by the abscission zone is what decides it, and for a
spring joint that moment is available exactly:

    |M| = k_knuckle * sqrt(theta_x^2 + theta_y^2)

The knuckle is a 2-DOF gimbal -- `_abscission_x` then `_abscission_y` -- so the
bending moment is the RESULTANT of the pair, never either one alone. Watching
only one axis misses any pull that is off-axis, which is most of them.

Reading the angle rather than a force-torque sensor is deliberate. It needs no
extra sensor in the model, it is the elastic moment by definition, and it is
already published: the generator emits a JointStatePublisher with
--sim-backend gz for exactly this. What it does NOT include is the damping term
c*theta_dot. That is the right choice: damping resists the RATE of bending, and
a fruit is detached by being bent far enough, not by being bent fast. Including
it would let a quick nudge that springs back register as a detachment.

LATCHING
--------
A detached fruit never reattaches. Fortress has no re-attach path once the
joint is removed, but the latch is not about that -- it is about the knuckle
RINGING. Phase 1 stiffened the knuckle 27x without changing its damping, so its
damping ratio fell by 5.2x and it now oscillates longer after a contact (D-29).
An un-latched supervisor would re-publish on every peak of that ringing, and
`ign topic -p` costs a process each time.

USAGE
    ./detach_supervisor.py --annotations bench_annotations.json \\
        --world tomato_plantation
    ./detach_supervisor.py --annotations a.json --world w --once --dry-run
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

DEG = 180.0 / math.pi


# ---------------------------------------------------------------------------
# gz transport, through the CLI
# ---------------------------------------------------------------------------
# There are no python gz-transport bindings on this image (VERIFIED: neither
# `ignition.transport13` nor `gz.transport13` imports), so the CLI is the
# transport. ua_ibvs_sim/gz_services.py reaches the same conclusion and this
# mirrors its subprocess handling, including reaping children -- this
# container's init is `sleep infinity` and never reaps, so an abandoned `ign`
# child becomes a permanent zombie holding a PID slot. See the development notes.
_EXE = None


def gz_exe():
    global _EXE
    if _EXE is None:
        for exe in ("ign", "gz"):
            try:
                p = subprocess.run([exe, "topic", "-h"],
                                   capture_output=True, text=True, timeout=10)
                if p.returncode == 0:
                    _EXE = exe
                    break
            except (OSError, subprocess.SubprocessError):
                continue
        if _EXE is None:
            sys.exit("neither 'ign' nor 'gz' is on PATH")
    return _EXE


def _run(args, timeout_s):
    try:
        p = subprocess.run([gz_exe()] + args, capture_output=True,
                           text=True, timeout=timeout_s)
        return p.returncode == 0, p.stdout
    except subprocess.TimeoutExpired:
        return False, ""
    except (OSError, subprocess.SubprocessError) as e:
        return False, str(e)


_JOINT_RE = re.compile(
    r'name:\s*"([^"]+)".*?axis1\s*\{(.*?)\n  \}', re.S)
_POS_RE = re.compile(r'position:\s*(-?[0-9.eE+-]+)')


def read_joint_angles(world, model, timeout_s=8.0):
    """{joint name: angle in rad} from one JointStatePublisher sample.

    Polls with `-n 1` rather than holding a streaming subscription: one sample
    carries EVERY joint in the model, so a single poll covers the whole crop
    however many fruit it has, and a short-lived child cannot leak a
    subscription if this process is killed mid-read.
    """
    topic = "/world/%s/model/%s/joint_state" % (world, model)
    ok, out = _run(["topic", "-e", "-t", topic, "-n", "1"], timeout_s)
    if not ok or not out:
        return {}
    angles = {}
    for m in _JOINT_RE.finditer(out):
        pos = _POS_RE.search(m.group(2))
        if pos:
            angles[m.group(1)] = float(pos.group(1))
    return angles


def publish_detach(topic, repeats=3):
    """Sever one DetachableJoint. Repeated because a single publish can be lost.

    `ign topic -p` creates a publisher, sends once and exits, and gz-transport
    discovery does not reliably complete inside that window. Detaching is
    idempotent -- severing an already-severed joint is a no-op and Fortress has
    no re-attach -- so repeating is safe. This is the same trick
    gz_services.clear_wrench uses, and the development notes records why it is needed.
    """
    ok = False
    for i in range(max(1, repeats)):
        ok, _ = _run(["topic", "-t", topic, "-m", "ignition.msgs.Empty",
                      "-p", "unused: true"], timeout_s=6.0)
        if not ok:
            return False
        if i + 1 < repeats:
            time.sleep(0.05)
    return ok


# ---------------------------------------------------------------------------
def load_fruit(path):
    with open(path) as fh:
        ann = json.load(fh)
    model = ann.get("model")
    out = []
    for f in ann.get("fruit", []):
        need = ("abscission_joint", "knuckle_stiffness_Nm_per_rad",
                "detach_bending_moment_Nm", "detach_topic")
        if any(k not in f for k in need):
            continue
        jx, jy = (f["abscission_joint"] + [None, None])[:2]
        out.append(dict(id=f["id"], jx=jx, jy=jy,
                        k=f["knuckle_stiffness_Nm_per_rad"],
                        Mb=f["detach_bending_moment_Nm"],
                        topic=f["detach_topic"],
                        model=f.get("detach_model", ""),
                        # Which model publishes this fruit's knuckle angles.
                        # make_detachable_sdf.py writes it, because splitting
                        # the plants out moves the joints -- and therefore the
                        # joint_state topic -- into a per-plant model.
                        js_model=f.get("joint_state_model", "")))
    return model, out


def main():
    ap = argparse.ArgumentParser(
        description="Detach fruit whose knuckle bending moment exceeds its "
                    "measured detachment moment.")
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--world", default="",
                    help="gz world name (default: the model name in the "
                         "annotations, which is what make_detachable_sdf.py "
                         "names the world it writes)")
    ap.add_argument("--model", default="",
                    help="plant model name (default: from the annotations)")
    ap.add_argument("--rate", type=float, default=10.0,
                    help="poll rate, Hz")
    ap.add_argument("--once", action="store_true",
                    help="evaluate a single sample and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="report crossings without publishing a detach")
    ap.add_argument("--verbose", action="store_true",
                    help="log every fruit every cycle, not just crossings")
    args = ap.parse_args()

    if not os.path.isfile(args.annotations):
        sys.exit("annotations not found: %s" % args.annotations)
    model_name, fruit = load_fruit(args.annotations)
    model = args.model or model_name
    world = args.world or model_name

    if not fruit:
        sys.exit("no fruit in %s carry detachment fields. Regenerate with\n"
                 "  generate_plantation.py --sim-backend gz"
                 % args.annotations)

    # One poll per model that publishes joints. Before the plants are split
    # that is a single model; afterwards it is one per plant, and each carries
    # only its own fruit -- so this stays one poll per plant however large the
    # crop, rather than one per fruit.
    js_models = sorted(set(f["js_model"] or model for f in fruit))

    print("detach_supervisor: %d fruit, world=%s, %d joint_state model(s) "
          "[%s], %.1f Hz%s"
          % (len(fruit), world, len(js_models),
             ", ".join(js_models[:3]) + ("..." if len(js_models) > 3 else ""),
             args.rate, "  [DRY RUN]" if args.dry_run else ""))
    sys.stdout.flush()

    detached = set()          # the latch: ids here are never revisited
    period = 1.0 / max(0.1, args.rate)
    empty_polls = 0

    while True:
        t0 = time.time()
        angles = {}
        for mn in js_models:
            angles.update(read_joint_angles(world, mn))

        if not angles:
            empty_polls += 1
            if empty_polls in (5, 25) or empty_polls % 100 == 0:
                print("  no joint_state after %d polls: is the world up, and "
                      "was it generated with --sim-backend gz (which emits "
                      "the JointStatePublisher)?" % empty_polls)
                sys.stdout.flush()
        else:
            empty_polls = 0

        for f in fruit:
            if f["id"] in detached:
                continue
            tx = angles.get(f["jx"])
            ty = angles.get(f["jy"])
            if tx is None and ty is None:
                continue
            theta = math.hypot(tx or 0.0, ty or 0.0)
            moment = f["k"] * theta

            if moment > f["Mb"]:
                # Convention: print the MEASURED value and the THRESHOLD it was
                # compared against, never a bare verdict. See the development notes.
                print("%s: DETACH  |M|=%.4f Nm > Mb=%.4f Nm  "
                      "(theta=%.3f rad = %.1f deg, k=%.4f Nm/rad)"
                      % (f["id"], moment, f["Mb"], theta, theta * DEG, f["k"]))
                sys.stdout.flush()
                if args.dry_run:
                    detached.add(f["id"])
                elif publish_detach(f["topic"]):
                    detached.add(f["id"])
                    print("    published -> %s  (%d/%d detached)"
                          % (f["topic"], len(detached), len(fruit)))
                else:
                    print("    PUBLISH FAILED -> %s, will retry next cycle"
                          % f["topic"])
                sys.stdout.flush()
            elif args.verbose:
                print("%s: hold    |M|=%.4f Nm <= Mb=%.4f Nm  "
                      "(theta=%.3f rad)" % (f["id"], moment, f["Mb"], theta))

        if args.once:
            break
        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)

    print("detach_supervisor: %d of %d fruit detached" % (len(detached),
                                                          len(fruit)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
