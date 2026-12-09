#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_physics.py -- audit the derived simulation parameters against the
measured biophysics they came from.

A URDF that parses is not a URDF that is right. This script recomputes every
derived quantity and cross-checks it three ways:

 1. HERTZ vs LATTICE. A lumped mass-spring shell is a linear spring, whereas
    real sphere-on-plane contact stiffens progressively as the contact patch
    grows (F ~ d^1.5). Taken alone the lattice is far too stiff at small
    indentation. The fix already in the model is that each shell node sits in
    SERIES with a Gazebo contact spring kp_node, and the series combination
    recovers roughly Hertzian behaviour. This script prints both so you can
    see the agreement (or lack of it) for your parameters.

 2. BIOYIELD. Predicted force at the measured bioyield deformation should
    land near the measured bioyield_N. Large disagreement means E_MPa and
    bioyield_N in the YAML came from different fruit and need re-fitting.

 3. STATIC SAG. The truss must droop under fruit load without the stem
    folding flat. Reports the stem bending moment against the clip stiffness.

 4. ABSCISSION REACHABILITY. A fruit that cannot be detached at any joint
    angle the model permits is not harvestable, however good the controller
    is. Compares the knuckle spring's available bending moment against the
    measured detachment moment, per cultivar.

Usage:  ./check_physics.py [--lod 3] [--cultivar round]
"""

import argparse
import math
import os
import sys

try:
    import yaml
except ImportError:
    sys.exit("PyYAML required:  pip install pyyaml")


# Must match generate_plantation.ABSCISSION_JOINT_LIMIT_RAD. Imported when the
# generator is importable so the two cannot drift; the literal is only a
# fallback for running this script from a tree where it is not.
try:
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from generate_plantation import (ABSCISSION_JOINT_LIMIT_RAD,
                                     LEAF_JOINT_LIMIT_RAD,
                                     LEAF_DROOP_RANGE_RAD,
                                     detach_moments,
                                     section_modulus_bending,
                                     leaf_petiole_stiffness,
                                     leaf_static_droop,
                                     make_parser, build_scene,
                                     conditioning, joint_frequencies)
except ImportError:                                   # pragma: no cover
    ABSCISSION_JOINT_LIMIT_RAD = 1.2
    LEAF_JOINT_LIMIT_RAD = 1.4
    LEAF_DROOP_RANGE_RAD = (-0.30, -0.10)
    detach_moments = None
    section_modulus_bending = None
    leaf_petiole_stiffness = leaf_static_droop = None
    make_parser = build_scene = conditioning = joint_frequencies = None

# What a healthy indeterminate tomato canopy actually does. Leaves flatter than
# this shade the crop badly and occlude less fruit than they should; leaves
# steeper than this are a wilting plant.
LEAF_DROOP_TARGET_DEG = (40.0, 50.0)

# Integration criterion. A linear spring integrated explicitly is stable only
# while omega*dt is well under 2; 0.3 is the usual engineering margin and is
# what peduncle.support_multiplier's own sizing table in the YAML is written
# against, so the same number is used here.
OMEGA_DT_TARGET = 0.30

# A knuckle whose detach angle sits this close to its travel limit is treated
# as unreachable: the last few degrees before a hard stop are exactly where a
# stiff contact constraint fights the spring, so a detach that only happens
# there will not happen reliably.
DETACH_ANGLE_MARGIN = 0.80


def hertz_force(E, nu, R, d):
    e_star = E / (1.0 - nu * nu)
    return (4.0 / 3.0) * e_star * math.sqrt(R) * (d ** 1.5)


def hertz_stiffness(E, nu, R, d0):
    e_star = E / (1.0 - nu * nu)
    return 2.0 * e_star * math.sqrt(R * d0)


def max_step_size_report(data, scene_args, top=8):
    """For the scene as configured: stiffest joint, its omega, and the dt bound.

    Prints BOTH frequencies per joint. They answer different questions and
    conflating them is how D-29 got this wrong:

      w_local    the child link oscillating against its neighbours. This is the
                 FAST mode and it is what bounds the timestep.
      w_subtree  everything distal to the joint swinging as one locked body.
                 The SLOW mode -- how the truss sways.

    The YAML's peduncle.support_multiplier table quotes the SUBTREE figure
    ("omega*dt stays at 0.13"). That number is right for what it describes and
    is not a timestep bound.
    """
    if build_scene is None:                           # pragma: no cover
        print("generate_plantation.py not importable; skipping")
        return 0
    u, _fb = build_scene(scene_args, data)
    cond = conditioning(u, target=OMEGA_DT_TARGET)
    freqs = sorted(joint_frequencies(u), reverse=True)

    print("=" * 78)
    print("MAX STEP SIZE   cultivar=%s  lod=%s  canopy=%s  %d links %d DOF"
          % (scene_args.cultivar, scene_args.lod, scene_args.canopy_dof,
             len(u.links), u.n_dof))
    print("=" * 78)
    if not freqs:
        print("  no spring joints in this scene; any step size integrates.")
        return 0

    print("%-22s %-9s %9s %10s %9s %9s %9s"
          % ("joint", "type", "k", "I_eff", "w_local", "w_subtree", "zeta"))
    print("-" * 78)
    for w_l, w_s, jn, jt, k, ieff, z in freqs[:top]:
        print("%-22s %-9s %9.4g %10.4g %9.0f %9.0f %9.4g"
              % (jn[:22], jt, k, ieff, w_l, w_s, z))
    print("-" * 78)
    print("stiffest joint     : %s (%s)" % (cond["worst"], cond["worst_type"]))
    print("  omega            : %.0f rad/s   zeta = %.4g"
          % (cond["omega"], cond["zeta"]))
    print("  omega*dt @ 1 ms  : %.1f        (want <= %.2f)"
          % (cond["omega_dt_ref"], OMEGA_DT_TARGET))
    print("  MAX STEP SIZE    : %.3e s   (%.2f us)"
          % (cond["dt_max"], cond["dt_max"] * 1e6))
    if cond.get("osc_worst"):
        print("")
        print("stiffest UNDERDAMPED joint (zeta < 1), the one that can ring:")
        print("  %s (%s)  omega = %.0f rad/s  zeta = %.3g"
              % (cond["osc_worst"], cond["osc_worst_type"],
                 cond["osc_omega"], cond["osc_zeta"]))
        print("  max step size    : %.3e s   (%.2f us)"
              % (cond["osc_dt_max"], cond["osc_dt_max"] * 1e6))
    else:
        print("")
        print("No underdamped spring joint: every one has zeta >= 1.")
    print("")
    print("READ THE zeta COLUMN BEFORE ACTING ON omega. The canopy dampers are")
    print("sized against the inertia each joint actually SWINGS -- its whole")
    print("distal subtree -- so measured against the near-massless intermediate")
    print("link of the same gimbal the identical damper gives zeta in the")
    print("thousands. Those modes do not oscillate, they relax, and the model")
    print("asks for <implicitSpringDamper>true</implicitSpringDamper>, which is")
    print("integrated implicitly and is not bound by omega*dt at all. The")
    print("MAX STEP SIZE above is therefore the CONSERVATIVE explicit-integration")
    print("number; the underdamped figure is the one to size a world file from.")
    print("")
    print("mass ratio (all links)     : %.3g   (%.4g .. %.4g kg)"
          % (cond["mass_ratio"], cond["mass_min"], cond["mass_max"]))
    print("mass ratio (dynamic only)  : %.3g   (%.4g .. %.4g kg)%s"
          % (cond["dyn_mass_ratio"], cond["dyn_mass_min"],
             cond["dyn_mass_max"],
             "   EXCEEDS 1e5" if cond["dyn_mass_ratio"] > 1e5 else ""))
    print("")
    print("The 'all links' ratio counts the greenhouse -- a 200 kg structural")
    print("link welded to the world through fixed joints only. It never moves,")
    print("so it does not condition anything the solver inverts. The DYNAMIC")
    print("ratio is the one to act on, and after Phase 3's model split each")
    print("plant and each fruit is its own island, which narrows it further.")
    return 1 if cond["dyn_mass_ratio"] > 1e5 else 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(
        here, "..", "config", "tomato_biophysics.yaml"))
    ap.add_argument("--lod", type=int, default=3)
    ap.add_argument("--stage", default="red")
    ap.add_argument("--indentation", type=float, default=0.002)
    ap.add_argument("--max-step-size", action="store_true",
                    help="report the stiffest joint, its omega, and the "
                         "largest timestep meeting omega*dt <= %.2f for the "
                         "scene as configured, then exit. Any generator flag "
                         "may follow to shape that scene, e.g.\n"
                         "  ./check_physics.py --max-step-size -- "
                         "--cultivar round --canopy-dof full --lod 1"
                         % OMEGA_DT_TARGET)
    ap.add_argument("--leaf-turgor", type=float, default=None,
                    help="override leaf.turgor_multiplier in the LEAF DROOP "
                         "table only, to explore the tuning or to reproduce "
                         "a stop-out (try 0.4)")
    ap.add_argument("--legacy-knuckle", action="store_true",
                    help="score the abscission table with the PRE-FIX knuckle "
                         "stiffness (0.35 * E*I/L_pedicel) instead of "
                         "E*I/L_zone. Kept so the regression this check was "
                         "written to catch can be reproduced on demand.")
    args, rest = ap.parse_known_args()

    with open(args.data) as fh:
        d = yaml.safe_load(fh)

    if args.max_step_size:
        scene_args = make_parser().parse_args(
            [a for a in rest if a != "--"] + ["--data", args.data])
        sys.exit(max_step_size_report(d, scene_args))

    N = {2: 6, 3: 26, 4: 42}[args.lod]
    st = d["ripeness_stages"][args.stage]
    nu = st["nu"]
    zeta = max(0.08, 0.5 * st["tan_delta"])
    d0 = args.indentation

    print("=" * 78)
    print("SHELL LATTICE CALIBRATION   stage=%s  LOD%d (N=%d nodes)  d0=%.1f mm"
          % (args.stage, args.lod, N, d0 * 1e3))
    print("=" * 78)
    print("%-16s %7s %7s %8s %9s %9s %8s %8s"
          % ("cultivar", "R_mm", "m_g", "k_r", "kp_node", "k_series",
             "F@3mm", "Hertz"))
    print("-" * 78)

    for key, cul in d["cultivars"].items():
        E = st["E_MPa"] * 1e6 * cul.get("E_scale", 1.0)
        a = 0.5 * cul["d_eq_mm"] * 1e-3
        c = a * cul["polar_ratio"]
        R = (a * a * c) ** (1.0 / 3.0)
        m = cul["mass_g"] * 1e-3

        k_r = 4.0 * math.pi * E * R / N
        kp = hertz_stiffness(E, nu, R, d0)
        kp_node = kp * 3.0 / N
        k_ser = 1.0 / (1.0 / k_r + 1.0 / kp_node)

        # a flat plate engages roughly a sixth of the shell
        n_c = max(2.0, N / 6.0)
        f_lattice = k_ser * n_c * 0.003
        f_hertz = hertz_force(E, nu, R, 0.003)

        print("%-16s %7.1f %7.1f %8.0f %9.0f %9.0f %8.1f %8.1f"
              % (key, R * 1e3, m * 1e3, k_r, kp_node, k_ser,
                 f_lattice, f_hertz))

    print("-" * 78)
    print("k_r      radial node spring, 4*pi*E*R/N                 [N/m]")
    print("kp_node  per-node Gazebo contact spring, 3*kp/N         [N/m]")
    print("k_series series combination -- what the gripper feels   [N/m]")
    print("F@3mm    lattice force at 3 mm indentation              [N]")
    print("Hertz    analytic sphere-on-plane force at 3 mm         [N]")
    print("\nF@3mm and Hertz should agree within a factor of ~2. They will not")
    print("match exactly: Hertz is nonlinear (F ~ d^1.5), the lattice is")
    print("piecewise linear. If they diverge by more than ~3x, adjust")
    print("--contact-indentation (d0) rather than fudging E_MPa.")

    # ---- bioyield cross-check -------------------------------------------
    print("\n" + "=" * 78)
    print("BIOYIELD CROSS-CHECK   (is E_MPa consistent with bioyield_N?)")
    print("=" * 78)
    print("%-12s %8s %8s %10s %10s %8s"
          % ("stage", "E_MPa", "meas_N", "d_at_meas", "F@5mm", "verdict"))
    print("-" * 78)
    a = 0.0325
    c = a * 0.89
    R = (a * a * c) ** (1.0 / 3.0)
    for skey in sorted(d["ripeness_stages"],
                       key=lambda s: d["ripeness_stages"][s]["index"]):
        s = d["ripeness_stages"][skey]
        E = s["E_MPa"] * 1e6
        Fm = s["bioyield_N"]
        e_star = E / (1.0 - s["nu"] ** 2)
        k = (4.0 / 3.0) * e_star * math.sqrt(R)
        d_at = (Fm / k) ** (2.0 / 3.0)
        f5 = hertz_force(E, s["nu"], R, 0.005)
        ok = "ok" if 0.002 <= d_at <= 0.009 else "CHECK"
        print("%-12s %8.2f %8.1f %9.2f mm %9.1f %8s"
              % (skey, s["E_MPa"], Fm, d_at * 1e3, f5, ok))
    print("-" * 78)
    print("d_at_meas is the indentation at which the Hertz model reaches the")
    print("measured bioyield force, for a 65 mm fruit. Literature puts")
    print("bioyield deformation at roughly 3-8 mm, so values in that band")
    print("mean E_MPa and bioyield_N are mutually consistent.")

    # ---- structural sag --------------------------------------------------
    print("\n" + "=" * 78)
    print("STRUCTURAL LOAD CHECK   (will the vine stand up?)")
    print("=" * 78)
    stem = d["stem"]
    E_s = stem["E_MPa"] * 1e6
    L = stem["internode_length_mm"] * 1e-3
    for label, dia_mm in (("base", stem["diameter_base_mm"]),
                          ("apex", stem["diameter_apex_mm"])):
        dia = dia_mm * 1e-3
        I = math.pi * dia ** 4 / 64.0
        k_th = E_s * I / L
        k_clip = k_th * stem["clip_stiffness_multiplier"]
        print("  %-5s d=%4.1f mm  I=%.3e m^4  k_theta=%7.3f Nm/rad  "
              "clipped=%7.2f Nm/rad" % (label, dia_mm, I, k_th, k_clip))

    print()
    for key, cul in d["cultivars"].items():
        wf = cul["fruits_per_truss"] * cul["mass_g"] * 1e-3 * 9.80665
        lever = cul["rachis_length_mm"] * 1e-3 * 0.5 + \
            d["peduncle"]["length_mm"] * 1e-3
        M = wf * lever
        dia = stem["diameter_base_mm"] * 1e-3
        k_th = E_s * math.pi * dia ** 4 / 64.0 / L
        theta = M / (k_th * stem["clip_stiffness_multiplier"])
        total = cul["fruits_per_truss"] * cul["trusses_per_plant"] * \
            cul["mass_g"] * 1e-3
        print("  %-16s truss load %5.1f N  moment %5.2f Nm  "
              "clipped tilt %5.1f deg  plant crop %5.2f kg"
              % (key, wf, M, math.degrees(theta), total))
    print("-" * 78)
    print("A clipped internode tilting more than ~25 deg under truss load")
    print("means the plant will fold in simulation: raise")
    print("clip_stiffness_multiplier or shorten clip_every_n_internodes.")
    print("Plant crop should land near 4-8 kg for an indeterminate")
    print("greenhouse cultivar over a full season.")

    n_fail = abscission_reachability(d, args.legacy_knuckle)
    n_leaf = leaf_droop(d, args.leaf_turgor)

    print("\n" + "=" * 78)
    if n_fail:
        print("SUMMARY: %d cultivar(s) have an UNREACHABLE abscission zone." % n_fail)
    else:
        print("SUMMARY: every cultivar's abscission zone is reachable.")
    if n_leaf:
        print("         %d leaf configuration(s) rest on the joint stop."
              % n_leaf)
    else:
        print("         Leaves hang clear of their stops.")
    print("=" * 78)


def leaf_droop(d, turgor_override=None):
    """Where does a leaf actually hang, and does it reach its hard stop?

    A leaf resting on its joint limit is not a leaf: the spring has been
    saturated, so the petiole no longer yields when the arm pushes it, and the
    canopy is rigid exactly where a harvester most needs it to give. That is
    the failure this checks for.

    ONLY MEANINGFUL UNDER --canopy-dof full. Everywhere else the leaf joints
    are fixed and the leaf sits wherever its origin puts it.

    Returns the number of failures.
    """
    lf = dict(d["leaf"])
    if turgor_override is not None:
        lf["turgor_multiplier"] = turgor_override
    k = leaf_petiole_stiffness(lf)
    lim = LEAF_JOINT_LIMIT_RAD
    lo_d, hi_d = LEAF_DROOP_RANGE_RAD
    tgt_lo, tgt_hi = LEAF_DROOP_TARGET_DEG

    print("\n" + "=" * 78)
    print("LEAF DROOP   (does the leaf hang like a leaf, or sit on its stop?)")
    print("  turgor_multiplier = %.3g   k_petiole = %.5f Nm/rad   "
          "limit = +/-%.1f rad" % (lf.get("turgor_multiplier", 1.0), k, lim))
    print("=" * 78)
    print("%-14s %10s %10s %10s %9s %8s"
          % ("petiole tilt", "theta", "theta_lin", "below horiz", "vs limit",
             "verdict"))
    print("%-14s %10s %10s %10s %9s %8s"
          % ("rad", "rad", "rad", "deg", "", ""))
    print("-" * 78)

    n_fail = 0
    for dr in (lo_d, 0.5 * (lo_d + hi_d), hi_d):
        th, al = leaf_static_droop(lf, dr)
        th_lin, _al_lin = leaf_static_droop(lf, dr, linear=True)
        on_stop = th >= lim
        in_band = tgt_lo <= math.degrees(al) <= tgt_hi
        if on_stop:
            n_fail += 1
        print("%-14.2f %10.3f %10.3f %10.1f %9s %8s"
              % (dr, th, th_lin, math.degrees(al),
                 "ON STOP" if on_stop else "ok",
                 "pass" if (not on_stop and in_band) else
                 ("FAIL" if on_stop else "off-band")))

    print("-" * 78)
    print("theta       joint deflection, solving k*th = m*g*L*cos(th + tilt)")
    print("theta_lin   the same with a HORIZONTAL moment arm, th = M/k")
    print("below horiz where the leaf ends up, = theta + tilt   [target %g-%g]"
          % (tgt_lo, tgt_hi))
    print("verdict     FAIL when theta reaches the joint limit")
    print("")
    print("THE TWO THETA COLUMNS DIFFER, AND THE LINEAR ONE IS WRONG. The")
    print("moment arm shortens as the leaf droops, so m*g*L*cos(alpha) is the")
    print("load, not m*g*L. At turgor 1.0 the linear form gives 2.02 rad and")
    print("declares the leaf pinned on its 1.4 rad stop; the real balance")
    print("gives 1.16 rad, inside the limit and still sprung. This package's")
    print("own notes recorded the linear figure, so the leaf was believed to")
    print("be resting on its stop when it was not.")
    print("")
    print("Reproduce a genuine stop-out with  --leaf-turgor 0.4  (below ~0.52")
    print("the spring really cannot hold the leaf off its limit).")
    return n_fail


def abscission_reachability(d, legacy=False):
    """Can the knuckle spring ever develop the measured detachment moment?

    The knuckle is a passive torsional spring. Bend it to angle theta and it
    develops M = k*theta, and it cannot be bent past its joint limit. So the
    largest bending moment the model can EVER put through the abscission zone
    is k * limit. If that is below detach_bending_moment_Nm, the fruit is
    undetachable at any joint angle the model permits -- no controller, and no
    amount of pulling, can harvest it. That is a property of the URDF, not of
    the harvesting policy, and it is invisible in simulation: the fruit simply
    never comes off and the run is scored as a control failure.

    Returns the number of cultivars that fail.
    """
    pdc = d["pedicel"]
    E = pdc["E_MPa"] * 1e6
    L_zone = pdc["abscission_zone_length_mm"] * 1e-3
    lim = ABSCISSION_JOINT_LIMIT_RAD
    ref = pdc.get("detach_moment_ref_cultivar")

    print("\n" + "=" * 78)
    print("ABSCISSION REACHABILITY   (can the fruit be detached at all?)")
    if legacy:
        print("  ** --legacy-knuckle: scoring the PRE-FIX 0.35 * E*I/L_pedicel **")
    else:
        print("  k_knuckle = E*I/L_zone,  L_zone = %.1f mm" % (L_zone * 1e3))
    if ref and section_modulus_bending is not None:
        d_ref = d["cultivars"][ref]["pedicel_diameter_mm"] * 1e-3
        sigma = pdc["detach_bending_moment_Nm"] / section_modulus_bending(d_ref)
        print("  M_detach  = sigma * pi*d^3/32,  sigma = %.1f MPa "
              "(from '%s', d=%.1f mm)" % (sigma * 1e-6, ref, d_ref * 1e3))
    else:
        print("  M_detach  = %.3f Nm, applied unchanged to every cultivar"
              % pdc["detach_bending_moment_Nm"])
    print("=" * 78)
    print("%-16s %7s %10s %9s %9s %9s %8s %6s"
          % ("cultivar", "d_ped", "k_knuckle", "M_detach", "M_max",
             "theta_det", "limit", "verdict"))
    print("%-16s %7s %10s %9s %9s %9s %8s %6s"
          % ("", "mm", "Nm/rad", "Nm", "Nm", "rad", "rad", ""))
    print("-" * 78)

    n_fail = 0
    for key, cul in d["cultivars"].items():
        dp = cul["pedicel_diameter_mm"] * 1e-3
        I = math.pi * dp ** 4 / 64.0
        if legacy:
            k_kn = 0.35 * E * I / (cul["pedicel_length_mm"] * 1e-3)
        else:
            k_kn = E * I / L_zone
        if detach_moments is not None:
            Mb = detach_moments(d, key)[0]
        else:                                         # pragma: no cover
            Mb = pdc["detach_bending_moment_Nm"]
        m_max = k_kn * lim
        theta = Mb / k_kn
        ok = theta <= DETACH_ANGLE_MARGIN * lim
        if not ok:
            n_fail += 1
        print("%-16s %7.1f %10.4f %9.4f %9.4f %9.2f %8.1f %6s"
              % (key, dp * 1e3, k_kn, Mb, m_max, theta, lim,
                 "pass" if ok else "FAIL"))

    print("-" * 78)
    print("k_knuckle  torsional spring of the abscission zone       [Nm/rad]")
    print("M_detach   this cultivar's detachment moment                 [Nm]")
    print("M_max      largest moment the spring can develop, k*limit    [Nm]")
    print("theta_det  angle at which M reaches M_detach                [rad]")
    print("verdict    FAIL when theta_det > %.0f%% of the joint limit"
          % (DETACH_ANGLE_MARGIN * 100))
    print("")
    print("A FAIL means theta_det is at or beyond the hard stop, so the")
    print("detachment moment is never developed and the fruit cannot come off.")
    print("")
    print("TWO REGRESSIONS ARE GUARDED HERE, and they are independent.")
    print("  1. The knuckle beam length. Reproduce the pre-fix knuckle with")
    print("       ./check_physics.py --legacy-knuckle")
    print("     which scores 0.35 * E*I/L_pedicel: ALL 10 cultivars fail it,")
    print("     by 11x on the round cultivar.")
    print("  2. Transferring the detachment moment between cultivars. Set")
    print("     pedicel.detach_moment_ref_cultivar to null and 5 of 10 fail")
    print("     (cherry, grape, cocktail, campari, pear) -- a single measured")
    print("     moment reused across a 1.9-4.6 mm diameter range implies a")
    print("     failure stress that varies 6x within one species. See D-29.")
    return n_fail


if __name__ == "__main__":
    main()
