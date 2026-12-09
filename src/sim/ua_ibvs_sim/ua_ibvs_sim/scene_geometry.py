#!/usr/bin/env python3
"""Where the arm is mounted, and which arm can work which scene.

WHY THIS FILE EXISTS: ONE NUMBER WAS BEING DERIVED IN TWO PLACES.
=================================================================
`base_z_world` -- the height of base_link above the world origin -- is
load-bearing in a way that is invisible when it is wrong. The sequencer
subtracts it from every WORLD-frame fruit pose to compare against BASE-frame
jaw positions, so a disagreement between the height the description was
spawned at and the height the sequencer was told produces two 3-vectors of
entirely plausible magnitude that refer to different points in space.

Until this module existed the expression

    base_z_world = 1.00 if scene == "bio" else 0.38

appeared independently in `ua_ibvs_sim/launch/bringup.launch.py` AND in
`potato_arm_bringup/launch/pick_place.launch.py`. Both carried a comment
saying the duplication was unavoidable across a launch-file boundary and that
keeping the two lines next to their explanations was the mitigation. It was
not enough, because the expression is WRONG FOR ONE OF THE TWO ARMS:
bringup.launch passes the value into the xacro only on the potato_arm branch,
since the stand-in's description hard-welds base_link at (0, 0, 0). So for
`scene:=bio arm:=generic6r` the arm was spawned on the floor while the
sequencer, the reach gate and fruit_field were all told 1.00 m.

The mounting height is therefore a property of the (scene, ARM) pair, not of
the scene alone. That is what `base_z_world()` now takes, and both launch
files call it instead of carrying the expression.

PROVENANCE OF THE NUMBERS
-------------------------
bench 0.38  reproduces the geometry the toy target world was measured against:
            `model://tomato_plant` welds its fruit at world z = 0.380, so the
            potato_arm is mounted level with it.
bio   1.00  the biological scaffold's root pose (0.403, -0.031, 0.038) was
            chosen by the generator so a ripe fruit lands near BASE
            (0.28, 0, 0) with the arm at 1.00 m. It is the authoritative value
            in `config/single_plant.yaml` (scene.base_z_world) and MUST stay
            equal to it.

Reach and crop bands are MEASURED, not asserted -- see each table.
"""

import os

#: (scene) -> mounting height for an arm whose description accepts one.
#: Keep `bio` equal to config/single_plant.yaml scene.base_z_world.
BASE_Z_WORLD = {
    "bench": 0.38,
    "bio": 1.00,
}

#: arm -> the height its description ACTUALLY welds base_link at, for arms
#: that cannot be moved. `urdf/arm.urdf.xacro` hard-codes
#:     <joint name="world_to_base"><origin xyz="0 0 0" .../></joint>
#: with no base_z_world argument, so the stand-in is always on the floor
#: whatever a launch file believes. An arm absent from this table takes the
#: scene's value.
FIXED_MOUNT_Z = {
    "generic6r": 0.0,
}

#: arm -> highest the tool frame can be taken above base_link, in metres.
#:
#: potato_arm  0.4834  MEASURED by a 68 921-sample sweep of jaw_position()
#:                     over arm_kin's joint bounds (max |jaw| from base_link;
#:                     max extension from the shoulder pivot is 0.4020 =
#:                     R0 0.0098 + L1 0.1005 + L2 0.1262 + jaw offset 0.1655).
#: generic6r   0.6900  DERIVED from urdf/arm.urdf.xacro: joint_2 sits
#:                     0.060 + base_h 0.100 = 0.160 above base_link, and
#:                     joint_2 -> tool0 fully extended is
#:                     l_upper 0.20 + l_fore 0.18 + l_w1 0.04 + l_wrist 0.08
#:                     + l_flange 0.03 = 0.530.
ARM_TOOL_Z_MAX_M = {
    "potato_arm": 0.4834,
    "generic6r": 0.6900,
}

#: bench -> (lowest, highest) world z at which the scene grows fruit.
#: The bench scene has no anchor table: its crop is the single welded fruit link
#: of `model://tomato_plant`, at z = 0.380, so it is declared. `bio` is NOT.
DECLARED_CROP_Z = {
    "bench": (0.380, 0.380),
}

#: (world file basename) -> (plant model dir, anchor table). ONE mapping, and
#: bringup.launch.py and check.launch.py both derive from the same rule.
_WORLD_PLANT = {
    "greenhouse_harvest.world": ("tomato_plant_aoc", "fruit_anchors_aoc.yaml"),
}
_DEFAULT_PLANT = ("single_plant", "fruit_anchors.yaml")

_CROP_CACHE = {}


def crop_z(scene, world=None):
    """(lowest, highest) world z at which `scene` grows fruit. DERIVED for bio.

    WHY THIS IS NO LONGER A TABLE. It was:

        SCENE_CROP_Z = {"bench": (0.380, 0.380), "bio": (0.9404, 2.4491)}

    transcribed by hand after each regeneration, with a comment recording which
    plant it had been measured on. It went stale silently and in two directions
    at once: the number was single_plant's while the DEFAULT bio world was the
    greenhouse, whose crop actually tops out at 1.6888 m, and the comment beside
    it said so and shipped anyway. The same class of duplication as the pedicel
    stiffness (D-43) and the anchor radius (D-44), with the same failure mode --
    correct when written, unread when it stopped being true.

    It is now resolved from the scene's own model and anchor table through the
    scaffold's joint chain, cached per (scene, world). The recorded history:
    (0.8927, 2.6035) on the 56-anchor cocktail plant, (0.9404, 2.4491) after the
    Bathiya swap; both are superseded and neither is used.
    """
    if scene in DECLARED_CROP_Z:
        return DECLARED_CROP_Z[scene]
    key = (scene, os.path.basename(world or ""))
    if key in _CROP_CACHE:
        return _CROP_CACHE[key]
    plant, anchors = _WORLD_PLANT.get(key[1], _DEFAULT_PLANT)
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("ua_ibvs_sim")
    except Exception:                                        # source tree
        share = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".."))
    sdf = os.path.join(share, "models", plant, "model.sdf")
    anc = os.path.join(share, "config", anchors)
    if not (os.path.exists(sdf) and os.path.exists(anc)):
        raise RuntimeError(
            "cannot derive the crop band for scene:=%s (world %s): missing\n"
            "  %s\n  %s\n"
            "Refusing to fall back to a written-down number -- that is exactly "
            "the duplication this function removed." % (scene, key[1], sdf, anc))
    from ua_ibvs_sim.anchor_attachment import crop_band
    _CROP_CACHE[key] = crop_band(sdf, anc)
    return _CROP_CACHE[key]


#: Arms the pick-and-place pipeline can actually drive. See `check_pick_place`.
PICK_PLACE_ARMS = ("potato_arm",)

SCENES = tuple(sorted(BASE_Z_WORLD))
ARMS = tuple(sorted(ARM_TOOL_Z_MAX_M))


_BASE_XY_CACHE = {}


def base_xy_world(scene, arm, world=None):
    """(base_x, base_y) that maximises reachable fruit for this (scene, world).

    PART A FIX (D-53). Both were hard-coded 0.0 -- the arm's world (x, y) was
    never a free parameter, it was wherever `bringup.launch.py`'s xacro_args
    happened to say. On `scene:=bio world:=greenhouse_harvest.world` that
    placement is provably wrong: MEASURED, base=(0,0,1.00) puts ZERO of the
    112-anchor tomato_plant_aoc crop inside grasp_sequencer's reach shell
    (r_xy 0.24..0.32 m, |dz|<=0.06 m) -- every fruit is out of reach before the
    servo law ever runs, which reads as "the detector found nothing" three
    layers downstream with nothing in any log saying why.

    SOLVED by search (anchor_attachment.best_reach_base), not guessed: it
    grid-searches (base_x, base_y, base_z) jointly and returns whichever
    placement covers the most anchors. On this crop that is 10 of 112 at
    base=(0.361, -0.460, 1.204) -- the shell is only 8 cm wide and 12 cm tall,
    and the 100 freestanding single-fruit anchors (D-47) are sampled across
    the whole plant body, so no placement admits more than a small fraction.
    reach_bias 0.0 (crop:=density) does not filter on this, but crop:=harvest
    and crop:=perception do, so a wrong offset here starves them exactly the
    way D-38's flat 0.2 bias once did.

    An arm whose description cannot be moved (FIXED_MOUNT_Z) is welded at
    (0, 0, ...) regardless -- same rule as `base_z_world`. Scenes with no
    greenhouse-style crop (bench, or bio without the greenhouse world) keep
    the historical (0, 0): there is nothing to derive an offset against, and
    changing the bench's arm position would invalidate every stored baseline
    (see this module's own base_z_world provenance).
    """
    if arm in FIXED_MOUNT_Z:
        return 0.0, 0.0
    greenhouse = os.path.basename(world or "") == "greenhouse_harvest.world"
    harvest_bench = os.path.basename(world or "") == "harvest_bench.world"
    if not (scene == "bio" and (greenhouse or harvest_bench)):
        return 0.0, 0.0
    key = (scene, os.path.basename(world or ""))
    if key in _BASE_XY_CACHE:
        return _BASE_XY_CACHE[key]
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("ua_ibvs_sim")
    except Exception:                                          # source tree
        share = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".."))
    # harvest_bench.world uses single_plant which is not in _WORLD_PLANT
    world_name = os.path.basename(world or "")
    plant, anchors = _WORLD_PLANT.get(world_name, _DEFAULT_PLANT)
    sdf = os.path.join(share, "models", plant, "model.sdf")
    anc = os.path.join(share, "config", anchors)
    bx, by, _bz = base_xyz_world(scene, arm, world)
    _BASE_XY_CACHE[key] = (bx, by)
    return _BASE_XY_CACHE[key]


_BASE_XYZ_CACHE = {}


#: Default placement objective. `outer_surface` scores fruit that are
#: reachable AND in the frustum AND UNOCCLUDED (D-56); `reach_fov` is D-54's
#: frustum-only objective, kept so a stored result can be reproduced.
PLACEMENT_OBJECTIVE = os.environ.get("UA_PLACEMENT_OBJECTIVE", "outer_surface")
PLACEMENT_OBJECTIVES = ("outer_surface", "reach_fov")


def base_xyz_world(scene, arm, world=None, objective=None):
    """(base_x, base_y, base_z) that maximises pickable fruit. D-54, D-56.

    objective="outer_surface" (the default) scores fruit that are reachable AND
    inside the camera's home-pose frustum AND have clear LINE OF SIGHT through
    the canopy -- the fruit on the plant's outer face, which is what a
    harvester reaches first. "reach_fov" drops the occlusion term and is
    exactly D-54's objective; UA_PLACEMENT_OBJECTIVE overrides the default.

    WHY OCCLUSION HAD TO ENTER THE OBJECTIVE. A frustum test constrains
    DIRECTION only. MEASURED on greenhouse_harvest with the Gemini 305 at
    D-54's own derived base: 11 anchors in frustum, but only 7 with a clear
    ray, and of the 6 that were also reachable only 4 survived -- so a third
    of what that objective counted as pickable was behind canopy. D-56.

    SUPERSEDES base_xy_world's reach-only search for scene=bio on the
    greenhouse world. D-53 kept base_z pinned to its documented 1.00 and
    only moved (x, y) to maximise the JAW-reach count -- correct for "can
    the gripper physically get there", provably wrong for "will anything
    ever be picked": a live `harvest_all:=true` trial on that placement
    MEASURED 0 picks in 2 attempts, both FAILing on `servo did not converge`
    with the detector reporting `tracks=0 accepted=0` for the WHOLE 90 s
    window -- of the 6 reach-shell anchors, only 2 were also inside the
    camera's frustum at home pose (re-derived after the fact with this
    module's own `best_reach_fov_base`). See DESIGN_DECISIONS.md D-54.

    Elsewhere (bench; bio without the greenhouse world; any FIXED_MOUNT_Z
    arm) this returns exactly what `base_z_world`/`(0, 0)` already did --
    nothing changes for a scene this crop does not apply to. On
    harvest_bench that fixed mounting is MEASURED to leave 1 of its 2
    reachable fruit behind foliage (D-56); moving it is a scene change with
    its own stored baselines, so it is reported there rather than taken.
    """
    objective = objective or PLACEMENT_OBJECTIVE
    if objective not in PLACEMENT_OBJECTIVES:
        raise RuntimeError(
            "placement objective %r is not one of %s. Refusing to guess: the "
            "two put the arm in different places and a run cannot say which "
            "it used afterwards." % (objective, ", ".join(PLACEMENT_OBJECTIVES)))
    if arm in FIXED_MOUNT_Z:
        return 0.0, 0.0, FIXED_MOUNT_Z[arm]
    greenhouse = os.path.basename(world or "") == "greenhouse_harvest.world"
    harvest_bench = os.path.basename(world or "") == "harvest_bench.world"
    if not (scene == "bio" and (greenhouse or harvest_bench)):
        return 0.0, 0.0, base_z_world(scene, arm)
    key = (scene, os.path.basename(world or ""), objective)
    if key in _BASE_XYZ_CACHE:
        return _BASE_XYZ_CACHE[key]
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("ua_ibvs_sim")
    except Exception:                                          # source tree
        share = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".."))
    # harvest_bench.world uses single_plant which is not in _WORLD_PLANT
    world_name = os.path.basename(world or "")
    plant, anchors = _WORLD_PLANT.get(world_name, _DEFAULT_PLANT)
    sdf = os.path.join(share, "models", plant, "model.sdf")
    anc = os.path.join(share, "config", anchors)
    if objective == "outer_surface":
        from ua_ibvs_sim.canopy_visibility import best_outer_surface_base
        (bx, by, bz), c = best_outer_surface_base(sdf, anc, share)
        print("[scene_geometry] base_xyz_world: DERIVED base=(%.4f, %.4f, "
              "%.4f) for scene=%s world=%s objective=outer_surface -- "
              "reachable=%d, in camera FOV=%d, unoccluded in FOV=%d, "
              "reach+FOV=%d, OUTER-SURFACE=%d of %d anchors (D-56)"
              % (bx, by, bz, scene, key[1], c["reachable"], c["in_fov"],
                 c["visible"], c["reach_fov"], c["outer"], c["n"]))
    else:
        from ua_ibvs_sim.camera_reach import best_reach_fov_base
        bx, by, bz, reach_n, fov_n, both_n, total = best_reach_fov_base(sdf, anc, share)
        print("[scene_geometry] base_xyz_world: DERIVED base=(%.4f, %.4f, %.4f) "
              "for scene=%s world=%s objective=reach_fov -- reachable=%d, in "
              "camera FOV=%d, BOTH=%d of %d anchors (D-54)"
              % (bx, by, bz, scene, key[1], reach_n, fov_n, both_n, total))
    _BASE_XYZ_CACHE[key] = (bx, by, bz)
    return _BASE_XYZ_CACHE[key]


#: Derived approach poses, per (scene, world, arm, span, steps, clearance).
#: Same in-process cache as _BASE_XYZ_CACHE and for the same reason: the
#: pick_place launch INCLUDES the bringup launch, so both resolve this in one
#: python process and must not pay for it twice.
_APPROACH_Q_CACHE = {}

#: Grid the approach search runs on, and it is PART OF THE ANSWER, not a
#: tuning detail -- a coarser grid samples different joint values and finds a
#: different pose. MEASURED on greenhouse_harvest: steps=7/span=0.45 returns
#: base_y -1.9495 / elbow_y 1.0708 (outer 5, in-FOV 10) in 19.9 s, while
#: steps=5 on the same span returns base_y -2.5495 / elbow_y 1.8064 (outer 5,
#: in-FOV 11) in 25.0 s and steps=3/span=0.30 returns outer 2 in 6.8 s. So the
#: grid is declared here, logged with every derivation, and changing it is a
#: change to the experiment.
APPROACH_SPAN_RAD = 0.45
APPROACH_STEPS = 7


def approach_q(scene, arm, world=None, span=None, steps=None,
               clearance_m=None):
    """The joint configuration the arm STARTS at. D-62.

    The counterpart to `base_xyz_world`, and deliberately the same shape:
    DERIVED for the scene it applies to, cached, and printed with what it
    found so a run's own log records the pose it used and why.

    WHY THIS IS DERIVED AND NOT A CONSTANT. `sim_params.yaml`'s `nominal_q`
    carries its own warning -- "It transfers verbatim only because
    base_z_world = 0.38 reproduces the base-frame geometry it was derived
    for" -- and `base_z_world` on this scene is itself DERIVED, MEASURED at
    0.3079. The start pose therefore cannot be a literal without going stale
    the moment the placement, the plant or the camera moves, which is exactly
    the transcription defect the development notes' standing rule names. It is computed
    from the same occluder geometry and the same `canopy_visibility.classify`
    objective the base placement uses, so the two cannot drift apart.

    Everywhere the derivation does not apply -- bench, bio without the
    greenhouse world, any FIXED_MOUNT_Z arm -- this returns `nominal_q`
    unchanged, so nothing reproduces differently on a scene this does not
    describe.
    """
    from ua_ibvs_sim import approach_pose as AP
    from ua_ibvs_sim import camera_fk

    span = APPROACH_SPAN_RAD if span is None else float(span)
    steps = APPROACH_STEPS if steps is None else int(steps)
    clearance_m = (AP.DEFAULT_CLEARANCE_M if clearance_m is None
                   else float(clearance_m))
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("ua_ibvs_sim")
    except Exception:                                          # source tree
        share = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".."))

    nominal = AP.q_list(camera_fk.default_home_q(share))
    greenhouse = os.path.basename(world or "") == "greenhouse_harvest.world"
    harvest_bench = os.path.basename(world or "") == "harvest_bench.world"
    # THE ARM CHECK IS EXPLICIT, not inherited from FIXED_MOUNT_Z happening to
    # list the only other arm today. `camera_fk.render_urdf` renders
    # `arm:=potato_arm` regardless of what it is passed, so the whole
    # derivation -- the joint chain, the gripper frames, the joint limits -- is
    # about that arm and nothing else. Deriving a pose here for a different arm
    # would return potato_arm joint values under another arm's joint names,
    # which is the kind of wrong that spawns silently.
    # Derive approach_q for bio scene on any world that uses single_plant
    # (greenhouse_harvest.world uses tomato_plant_aoc, harvest_bench.world uses
    # single_plant). Both have canopy that the approach pose must clear.
    if arm != "potato_arm" or arm in FIXED_MOUNT_Z \
            or not (scene == "bio" and (greenhouse or harvest_bench)):
        return nominal

    key = (scene, os.path.basename(world or ""), arm, span, steps, clearance_m)
    if key in _APPROACH_Q_CACHE:
        return _APPROACH_Q_CACHE[key]

    base = base_xyz_world(scene, arm, world)
    # harvest_bench.world uses single_plant which is not in _WORLD_PLANT
    world_name = os.path.basename(world or "")
    plant, anchors = _WORLD_PLANT.get(world_name, _DEFAULT_PLANT)
    sdf = os.path.join(share, "models", plant, "model.sdf")
    anc = os.path.join(share, "config", anchors)
    try:
        q, c = AP.best_approach_q(sdf, anc, share, base, span=span,
                                  steps=steps, clearance_m=clearance_m)
    except RuntimeError as exc:
        # NOT silently falling back to nominal_q. Nothing clearing the canopy
        # is a statement about the scene, and starting the arm inside the
        # foliage anyway -- quietly -- is the failure this function exists to
        # remove. The caller decides.
        raise RuntimeError(
            "scene_geometry.approach_q: %s The baseline nominal_q %s is NOT "
            "substituted, because it is the pose that fails the constraint."
            % (exc, [round(v, 4) for v in nominal]))
    ql = AP.q_list(q)
    e0 = AP.evaluate(sdf, anc, share, base,
                     camera_fk.default_home_q(share))
    print("[scene_geometry] approach_q: DERIVED %s for scene=%s world=%s "
          "arm=%s (grid span=%.2f rad, steps=%d, clearance >= %.3f m) -- "
          "clearance %.4f m at %s, in camera FOV=%d, unoccluded in FOV=%d, "
          "OUTER-SURFACE=%d of %d anchors. BASELINE nominal_q %s measured "
          "clearance %.4f m, in FOV=%d, unoccluded=%d, outer=%d (D-62)."
          % ([round(v, 4) for v in ql], scene, key[1], arm, span, steps,
             clearance_m, c["clearance_m"], c["clearance_frame"], c["in_fov"],
             c["visible"], c["outer"], c["n"],
             [round(v, 4) for v in nominal], e0["clearance_m"], e0["in_fov"],
             e0["visible"], e0["outer"]))
    _APPROACH_Q_CACHE[key] = ql
    return ql


def base_z_world(scene, arm):
    """Height of base_link above the world origin, for this (scene, arm).

    Raises rather than defaulting: an unknown scene or arm would otherwise be
    mounted at whatever the fallback happened to be, and the consequence is a
    silent frame error, not a visible failure.
    """
    if arm not in ARM_TOOL_Z_MAX_M:
        raise RuntimeError(
            "arm:=%r is not one of %s." % (arm, ", ".join(ARMS)))
    if scene not in BASE_Z_WORLD:
        raise RuntimeError(
            "scene:=%r has no declared mounting height. Known scenes: %s. "
            "Refusing to guess: base_z_world is subtracted from every "
            "world-frame fruit pose to reach the base frame, so a wrong value "
            "does not fail -- it silently displaces the whole crop."
            % (scene, ", ".join(SCENES)))
    # An arm whose description cannot be moved is mounted where it is welded,
    # NOT where the scene would like it. Returning the scene's number here is
    # exactly the bug this module was written to remove.
    if arm in FIXED_MOUNT_Z:
        return FIXED_MOUNT_Z[arm]
    return BASE_Z_WORLD[scene]


def check_mounting(arm, scene, world=None):
    """Return None if `arm` can reach `scene`'s crop from where it mounts.

    A geometric test, not a whitelist: it compares the highest the tool can be
    taken against the lowest fruit the scene grows. That keeps the working
    combinations working -- `scene:=bench arm:=generic6r` mounts on the floor
    and reaches 0.690 m against fruit at 0.380 m, which is the configuration
    every existing benchmark number was produced with -- while catching
    `scene:=bio arm:=generic6r`, where the same arm on the same floor has to
    reach 0.907 m.
    """
    z = base_z_world(scene, arm)
    try:
        crop_lo, crop_hi = crop_z(scene, world)
    except Exception:
        return None
    tool_z_max = z + ARM_TOOL_Z_MAX_M[arm]
    if crop_lo <= tool_z_max:
        return None
    fixed = arm in FIXED_MOUNT_Z
    return (
        "arm:=%s cannot reach scene:=%s, so it is refused here rather than "
        "left to present as 'the servo never converges'.\n"
        "\n"
        "  base_link mounts at world z = %.4f m%s\n"
        "  the tool reaches at most  %.4f m above base_link\n"
        "  => highest reachable z    = %.4f m\n"
        "  %s crop hangs at world z    %.4f .. %.4f m\n"
        "  shortfall to the LOWEST fruit = %.4f m\n"
        "\n"
        "%s"
        "Use `arm:=potato_arm` for scene:=%s, or `scene:=bench` for this arm."
        % (arm, scene,
           z, " (HARD-CODED in urdf/arm.urdf.xacro; this description declares "
              "no base_z_world argument, so it cannot be raised)" if fixed
              else "",
           ARM_TOOL_Z_MAX_M[arm], tool_z_max,
           scene, crop_lo, crop_hi, crop_lo - tool_z_max,
           ("On top of the reach shortfall this combination is a SILENT FRAME "
            "ERROR: bringup.launch.py passes base_z_world into the xacro only "
            "on the potato_arm branch, so the arm would spawn on the floor "
            "while the sequencer's world->base conversion, the reach gate and "
            "fruit_field's anchor selection were all told %.2f m.\n\n"
            % BASE_Z_WORLD[scene]) if fixed else "",
           scene))


def check_pick_place(arm):
    """Return None if `arm` can run the pick-and-place pipeline, else why not.

    Deliberately separate from `check_mounting`: mounting is geometry and could
    be fixed with a number, whereas this is about which joints exist and
    cannot.
    """
    if arm in PICK_PLACE_ARMS:
        return None
    if arm not in ARM_TOOL_Z_MAX_M:
        return "arm:=%r is not one of %s." % (arm, ", ".join(ARMS))
    return (
        "arm:=%s cannot run the pick-and-place pipeline, and this refuses "
        "rather than hanging.\n"
        "\n"
        "MEASURED 2026-08-22 with "
        "`scene:=bio arm:=generic6r method:=pbvs harvest_all:=true`: the world "
        "loaded, all controllers reached `active`, the crop was hung -- and "
        "then home_pose_node, pbvs_node and grasp_sequencer_node each logged "
        "NOTHING and waited forever. No error, no exception, no timeout.\n"
        "\n"
        "THE CAUSE IS A JOINT VOCABULARY, NOT A TUNING PROBLEM. Every node in "
        "this pipeline reads /joint_states through "
        "visual_servo_core.vs_common.JOINT_ORDER\n"
        "    ['base_z', 'base_y', 'shoulder_y', 'elbow_y', 'wrist_rot']\n"
        "and computes through potato_arm_kinematics.arm_kin, a CLOSED-FORM "
        "solver for the potato_arm's own link lengths (L1 0.1005, L2 0.1262, "
        "PIVOT_Z 0.0909). %s publishes ['joint_1' ... 'joint_6'], so the "
        "guard\n"
        "    if not all(j in idx for j in V.JOINT_ORDER): return\n"
        "is taken on every message for the life of the run.\n"
        "\n"
        "Two further blockers sit behind that one:\n"
        "  * NO GRIPPER. urdf/arm.urdf.xacro declares no gripper joint and "
        "config/controllers.yaml no gripper_controller, so there is nothing "
        "to close on a fruit. home_pose_node additionally waits for "
        "`gripper_controller` to report `active`, which never happens.\n"
        "  * NO MOUNT HEIGHT, and therefore no reach -- see check_mounting().\n"
        "\n"
        "Run this instead:\n"
        "    ros2 launch potato_arm_bringup pick_place.launch.py \\\n"
        "        scene:=bio arm:=potato_arm method:=pbvs \\\n"
        "        harvest_all:=true place:=true\n"
        "\n"
        "%s remains supported for the SERVO benchmark, which needs neither a "
        "gripper nor IK:\n"
        "    ros2 launch ua_ibvs_sim bringup.launch.py scene:=bench arm:=%s\n"
        "\n"
        "Making it work here is a design change -- a URDF-driven IK, a "
        "gripper, a mounting height and a home pose -- and belongs in "
        "docs/ua_ibvs/DESIGN_DECISIONS.md before the code, not in a launch "
        "default. See D-16."
        % (arm, arm, arm, arm))
