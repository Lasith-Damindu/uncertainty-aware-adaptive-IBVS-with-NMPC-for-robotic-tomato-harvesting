"""Sensor-only grasp verification: is something held between the fingers?

THE RUNTIME DECISION USES SENSORS, NEVER THE SIMULATOR'S GROUND TRUTH.
User decision 2026-10-29 (readiness plan T1.1/T1.7): the sequencer decides
whether a grasp succeeded from what a real gripper can measure -- the finger
position and the pad forces -- and a separate scoring node judges the same
grasp against ground truth and logs it beside this verdict. The sequencer never
reads that score. (The design-decision register this would normally go in,
docs/ua_ibvs/DESIGN_DECISIONS.md, was removed from the tree in 3d1a3a2.)

THE THRESHOLDS ARE DERIVED, NOT TUNED.
  touch    = R_prior + finger_half_thickness
             the finger position at which a prior-sized fruit is first touched:
             the pad face sits half a finger thickness inboard of the joint
             origin (the finger collision box in the URDF).
  gap_min  = closed_cmd + (touch - closed_cmd) / 2
             halfway between "nothing in the jaw" (the fingers reach the closed
             command) and "a prior-sized fruit, not yet squeezed".
  force_min = effort_limit / 2
             both pads must carry at least half the actuator's force limit
             (the URDF effort of the finger joint).
Nothing here was fitted to a run.

THE GAP DOES NOT GATE BY DEFAULT (user decision 2026-10-29). The first Gazebo
check (Report_results/T1/T1.1_integration.md) showed the gap derivation's
"equatorial, barely squeezed" assumption failing: two fruit that genuinely
detached into the jaw left the fingers at 19.7 and 17.8 mm against gap_min
20.2 mm. Re-fitting gap_min to those numbers would be tuning to pass, so the
verdict is FORCE ONLY for now (both pads >= force_min) and the gap is reported
beside it. The known cost: a stem pinched between the pads (fingers at 11.4 mm,
both pads ~6 N in the same run) reads as held. use_gap=True restores the
gap + force rule (launch flag grasp_gap_gate).
"""
import xml.etree.ElementTree as ET

import numpy as np


def finger_geometry_from_urdf(urdf_xml, finger_link, grip_joint, axis_index=1):
    """(finger_half_thickness_m, effort_limit_N) from the expanded URDF.

    The thickness is the finger collision box's extent along the closing
    axis (`axis_index`, y for this arm's prismatic fingers); the effort is the
    finger joint's <limit effort>. Raises ValueError with what was missing, so
    a renamed link fails loudly instead of yielding a default.
    """
    root = ET.fromstring(urdf_xml)
    link = next((l for l in root.iter("link") if l.get("name") == finger_link), None)
    if link is None:
        raise ValueError("no link %r in robot_description" % finger_link)
    box = link.find("collision/geometry/box")
    if box is None:
        raise ValueError("link %r has no collision box" % finger_link)
    size = [float(v) for v in box.get("size").split()]
    joint = next((j for j in root.iter("joint") if j.get("name") == grip_joint), None)
    if joint is None or joint.find("limit") is None:
        raise ValueError("no joint %r with a <limit> in robot_description" % grip_joint)
    return size[axis_index] / 2.0, float(joint.find("limit").get("effort"))


def thresholds(closed_cmd, fruit_radius_m, finger_half_thickness, effort_limit):
    """(gap_min_m, force_min_N); see the module docstring for the derivation."""
    touch = fruit_radius_m + finger_half_thickness
    return closed_cmd + 0.5 * (touch - closed_cmd), 0.5 * effort_limit


def sensor_grasp_verdict(finger_pos, pad_forces, gap_min, force_min, use_gap=False):
    """(held, detail) from finger-position and pad-force samples of one window.

    finger_pos: sequence of finger joint positions (m, per finger)
    pad_forces: sequence of [F_left, F_right] (N)
    The window's MEDIAN is judged, so one glitched sample cannot decide it.
    Every verdict prints the measured value against its threshold.
    """
    if len(finger_pos) == 0 or len(pad_forces) == 0:
        return False, ("no samples (finger=%d, pad_force=%d): cannot verify"
                       % (len(finger_pos), len(pad_forces)))
    gap = float(np.median(np.asarray(finger_pos, float)))
    f = np.median(np.asarray(pad_forces, float), axis=0)
    f_min = float(np.min(f))
    ok_gap, ok_force = gap >= gap_min, f_min >= force_min
    detail = ("finger %.4f m %s gap_min %.4f%s; weaker pad %.2f N %s force_min %.2f "
              "(pads %s)" % (gap, ">=" if ok_gap else "<", gap_min,
                             "" if use_gap else " (logged, not gating)", f_min,
                             ">=" if ok_force else "<", force_min,
                             np.round(f, 2).tolist()))
    return bool(ok_force and (ok_gap or not use_gap)), detail


def wrist_load_delta(before, after):
    """Load the grasp added at the wrist, N: median |F| after minus before.

    MAGNITUDES, not vectors: the gripper's own weight has the same magnitude
    in any orientation, and the bend-and-pull (T3.5) turns the gripper ~32 deg
    between the two windows, which would move its weight between the vector
    components by more than a fruit weighs. A held, detached fruit adds its
    weight; one still on the plant adds the pedicel's pull as well.
    before / after: sequences of (Fx, Fy, Fz). None when either is empty.
    """
    if len(before) == 0 or len(after) == 0:
        return None
    mag = lambda w: float(np.median(np.linalg.norm(np.asarray(w, float), axis=1)))
    return mag(after) - mag(before)


def wrist_term(delta, wrist_min, use_wrist=False):
    """(ok, detail) for the wrist-load part of the verdict (readiness T3.8).

    wrist_min = half the cultivar's fruit weight, the same "half the nominal
    value" rule as force_min. Logged beside the other terms; gating only with
    use_wrist (grasp_wrist_gate).
    """
    if delta is None:
        return (not use_wrist), "wrist load: no samples%s" % ("" if use_wrist else " (logged, not gating)")
    ok = delta >= wrist_min
    return (ok or not use_wrist), "wrist load %+.2f N %s wrist_min %.2f%s" % (
        delta, ">=" if ok else "<", wrist_min, "" if use_wrist else " (logged, not gating)")
