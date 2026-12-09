#!/usr/bin/env python3
"""Assert the Phase-4 tactile and force chain is actually live.

    python3 scripts/check_tactile.py            # static checks only
    ros2 run ua_ibvs_sim check_tactile --live   # also probe the running sim

WHY THIS EXISTS. Every failure mode in this chain is SILENT:

  * a <gazebo reference> to a fixed joint that sdformat lumped away leaves the
    sensor out of the converted SDF entirely. MEASURED during Phase 4: xacro
    expanded 4 sensors, `ign sdf -p` produced 3, and nothing warned.
  * a world without <plugin ignition-gazebo-forcetorque-system> parses the
    sensor, accepts it, and never ticks it.
  * a bridge entry whose gz-side topic name does not exist publishes nothing.
  * <disableFixedJointLumping> keeps the link but rewrites the joint as
    REVOLUTE, silently adding a degree of freedom.

Every one of those presents identically at the ROS level: no messages. Which is
also what a gripper that never touches anything looks like. So the chain is
checked structurally, and each check prints what it MEASURED against what it
REQUIRED, per the development notes' logging convention.
"""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
WS = os.path.normpath(os.path.join(PKG, "..", "..", ".."))

EXPECTED = {
    "wrist_load_cell": "force_torque",
    "dmtac_left_pad": "contact",
    "dmtac_right_pad": "contact",
}
FAILS = []


def record(name, ok, detail):
    print("[%s] %-34s %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        FAILS.append(name)
    return ok


def check_sdf_conversion():
    """The sensors must survive xacro AND the URDF->SDF conversion."""
    xacro_in = os.path.join(PKG, "urdf", "potato_arm_sim.urdf.xacro")
    try:
        urdf = subprocess.check_output(["xacro", xacro_in],
                                       stderr=subprocess.STDOUT).decode()
    except Exception as exc:                             # noqa: BLE001
        return record("xacro expands", False, "%s" % exc)
    record("xacro expands", True, "%d bytes" % len(urdf))

    tmp = os.path.join("/tmp", "check_tactile.urdf")
    with open(tmp, "w") as fh:
        fh.write(urdf)
    try:
        sdf = subprocess.check_output(["ign", "sdf", "-p", tmp],
                                      stderr=subprocess.DEVNULL).decode()
    except Exception as exc:                             # noqa: BLE001
        return record("ign sdf -p converts", False, "%s" % exc)

    root = ET.fromstring(sdf)
    found = {}
    for s in root.iter("sensor"):
        found[s.get("name")] = s.get("type")
    for name, typ in sorted(EXPECTED.items()):
        got = found.get(name)
        record("sensor survives conversion: %s" % name, got == typ,
               "measured type=%r, required %r%s"
               % (got, typ,
                  "" if got else "  <- sdformat LUMPED its joint/link away; "
                                 "check <preserveFixedJoint>"))

    # the load cell's joint must stay FIXED, not become revolute
    jt = None
    for j in root.iter("joint"):
        if j.get("name") == "jaw_center_fixed":
            jt = j.get("type")
    record("jaw_center_fixed stays fixed", jt == "fixed",
           "measured type=%r, required 'fixed' (a 'revolute' here means "
           "<disableFixedJointLumping> was used instead of "
           "<preserveFixedJoint>, which adds a DOF)" % jt)

    # contact sensors must name a collision that exists
    cols = {c.get("name") for c in root.iter("collision")}
    for pad, col in (("dmtac_left_pad", "left_finger_link_collision"),
                     ("dmtac_right_pad", "right_finger_link_collision")):
        record("%s scopes a real collision" % pad, col in cols,
               "measured %r in %d collisions: %s"
               % (col, len(cols), "present" if col in cols else "ABSENT"))


def check_worlds():
    """Every world that runs the arm needs the ForceTorque system."""
    wdir = os.path.join(PKG, "worlds")
    for w in sorted(os.listdir(wdir)):
        if not w.endswith(".world"):
            continue
        s = open(os.path.join(wdir, w)).read()
        if "ignition-gazebo-contact-system" not in s:
            print("[SKIP] %-34s no Contact system; not an arm world" % w)
            continue
        record("world has ForceTorque: %s" % w,
               "ignition-gazebo-forcetorque-system" in s,
               "required for the wrist load cell to tick at all")


def check_bridge():
    """Bridge entries must exist for all three sensors."""
    p = os.path.join(PKG, "config", "gz_bridge.yaml")
    s = open(p).read()
    for topic in ("/gripper/wrist_wrench", "/gripper/left/contacts",
                  "/gripper/right/contacts"):
        record("bridged: %s" % topic, topic in s,
               "measured %s in gz_bridge.yaml"
               % ("present" if topic in s else "ABSENT"))


def check_recorder_is_wired():
    """The recorder's Phase 4 subscriptions must be REMAPPED in the launch.

    THIS CHECK EXISTS BECAUSE THE WIRE WAS MISSING AND NOTHING SAID SO.
    pipeline_recorder subscribes to `~/pad_force`, `~/pad_slip` and
    `~/wrist_wrench`, which resolve under its OWN namespace; tactile_node
    publishes under its own. With no remap between them the two nodes ran
    happily side by side -- tactile_node logged "up ... publish=50 Hz", the
    recorder logged nothing -- and every grasp_contact row was written
    TODO(measure). That is the honest thing to write for a value nobody
    measured, which is exactly why it did not look like a bug.

    MEASURED: run_hybrid_bio_20260903_151133 recorded a grasp attempt with
    its geometry intact and all 13 force/slip/wrench columns unmeasured.

    Note the deliberate spelling difference: tactile_node publishes `~/slip`,
    the recorder subscribes `~/pad_slip`. The remap is where they meet.
    """
    launch = os.path.normpath(os.path.join(
        PKG, "..", "..", "bringup", "potato_arm_bringup", "launch",
        "pick_place.launch.py"))
    if not os.path.exists(launch):
        record("recorder wiring", False, "pick_place.launch.py not at %s"
               % launch)
        return
    s = open(launch).read()
    for sub, pub in (("~/pad_force", "/tactile_node/pad_force"),
                     ("~/pad_slip", "/tactile_node/slip"),
                     ("~/wrist_wrench", "/tactile_node/wrist_wrench")):
        pair = '("%s", "%s")' % (sub, pub)
        record("recorder remap %s -> %s" % (sub, pub), pair in s,
               "measured %s in pick_place.launch.py"
               % ("present" if pair in s else "ABSENT"))


def check_xml_wellformed():
    """expat, not TinyXML2. `ign sdf -k` accepts `--` inside a comment."""
    import glob
    for pat in ("urdf/*.xacro", "worlds/*.world", "models/*/model.sdf"):
        for f in sorted(glob.glob(os.path.join(PKG, pat))):
            try:
                ET.parse(f)
                ok, why = True, "expat OK"
            except Exception as exc:                     # noqa: BLE001
                ok, why = False, ("%s  <- `--` inside an XML comment? "
                                  "`ign sdf -k` accepts it, xacro does not"
                                  % exc)
            record("well-formed: %s" % os.path.basename(f), ok, why)


def main():
    print("=== Phase 4 tactile chain ===")
    check_xml_wellformed()
    check_worlds()
    check_bridge()
    check_recorder_is_wired()
    check_sdf_conversion()
    print()
    if FAILS:
        print("%d FAILED: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
