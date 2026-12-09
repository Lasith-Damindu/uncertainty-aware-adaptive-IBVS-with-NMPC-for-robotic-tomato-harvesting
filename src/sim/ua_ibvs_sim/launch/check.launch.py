"""Bring the benchmark up and run the acceptance check against it.

    ros2 launch ua_ibvs_sim check.launch.py
    ros2 launch ua_ibvs_sim check.launch.py arm:=generic6r
    ros2 launch ua_ibvs_sim check.launch.py scene:=bench

This is the gate. It does not check that the simulation runs; it checks that
the simulation is fit to produce publishable results. Run it headless -- the
viewer costs a core and contends with the renderer, and nothing here needs to
be looked at.

The checker exits non-zero on failure, and its output names every check with
the measured value and the threshold it was compared against.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ua_ibvs_sim import gemini305 as G305
from ua_ibvs_sim import scene_geometry as SG


def _setup(context, *args, **kwargs):
    pkg = get_package_share_directory("ua_ibvs_sim")
    arm = LaunchConfiguration("arm").perform(context)
    scene = LaunchConfiguration("scene").perform(context)
    stereo = LaunchConfiguration("stereo").perform(context)

    # Resolve world argument first (used for both bringup and approach_q derivation)
    _world_arg = LaunchConfiguration("world").perform(context)
    if not _world_arg:
        _world_arg = ("harvest_bench.world" if scene == "bio"
                      else "ibvs_bench.world")

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg, "launch", "bringup.launch.py")),
        launch_arguments={
            "arm": arm,
            "scene": scene,
            "base": LaunchConfiguration("base").perform(context),
            "gui": LaunchConfiguration("gui").perform(context),
            "paused": "false",
            "stereo": stereo,
            "world": _world_arg,
            "gripper_type": LaunchConfiguration("gripper_type").perform(context),
        }.items())

    # nominal_q must match the spawn pose the description was rendered with;
    # check_holds_pose compares against it. Use the SAME derivation as bringup
    # (SG.approach_q) so the check matches the actual spawn pose, not a stale
    # hardcoded value that diverged when the base placement changed (D-62).
    _world_for_approach = _world_arg
    _full_world = os.path.join(pkg, "worlds", _world_for_approach)
    nominal_q = SG.approach_q(scene, arm, _full_world)
    if not _world_arg:
        # Mirror bringup's scene default. Kept as an explicit mirror rather than
        # imported, because bringup resolves it inside its own opaque function;
        # the acceptance guard below is the thing that would catch a drift.
        _world_arg = ("harvest_bench.world" if scene == "bio"
                      else "ibvs_bench.world")
    _greenhouse = os.path.basename(_world_arg) == "greenhouse_harvest.world"
    _plant = "tomato_plant_aoc" if _greenhouse else "single_plant"
    _anchors = ("fruit_anchors_aoc.yaml" if _greenhouse
                else "fruit_anchors.yaml")

    checker = Node(
        package="ua_ibvs_sim", executable="check_sim", output="screen",
        parameters=[{
            # The FOV check reads gemini305.yaml itself (camera_hfov < 0), so
            # the gate compares the renderer against the spec, not against a
            # number this launch restated (D-55).
            "stereo": G305.stereo_enabled(stereo),
            "nominal_q": nominal_q,
            "world": LaunchConfiguration("world_name").perform(context),
            # WHICH PLANT THIS RUN IS ACTUALLY FLYING AGAINST. The static
            # anchor-attachment guard needs the model file, not the running
            # world: an anchor table alone cannot say whether its pedicel roots
            # land on a branch. Derived from the world file name in exactly the
            # same place bringup.launch.py derives the anchor table, so the two
            # cannot disagree. See D-44.
            "plant_model_sdf": os.path.join(pkg, "models", _plant, "model.sdf"),
            "anchors_file": os.path.join(pkg, "config", _anchors),
            # WHICH FRUIT THE PEDICEL CHECK PUSHES ON, and it depends on
            # the scene because the two scenes attach fruit in completely
            # different ways.
            #
            #   bench  SCOPED, and it must be. Three copies of
            #          model://tomato_plant each carry a link called "fruit";
            #          an unscoped name is ambiguous and ApplyLinkWrench
            #          resolves it to whichever it finds first. MEASURED
            #          during the port: pushing "target_plant::fruit"
            #          deflected that fruit by 1.87 mm and left the two
            #          distractors at rest, which is both the right target and
            #          a confirmation that the scoping works.
            #
            #   bio    the crop is spawned by fruit_field as INDEPENDENT
            #          top-level models, so "fruit_00" is already unique and
            #          the scoping problem does not arise. The link inside it
            #          is called "fruit", hence the same ::fruit leaf.
            #
            # THE DEFLECTION THESE TWO MEASURE IS NOT THE SAME QUANTITY. In
            # the bench world the compliance is the toy plant's own revolute
            # pedicel; in the bio world it is the scaffold's truss plus the
            # DetachableJoint. Both are real DART springs, but they are
            # different springs -- a threshold tuned on one does not transfer,
            # and check_sim's pedicel numbers must be re-baselined per scene.
            # The entity whose POSE moves. On bio the fruit is a top-level
            # model, so its link's pose is model-relative and constant; watch
            # the model. On bench the fruit is a link inside the plant, so the
            # scoped name is both the wrench target and the moving entity.
            "fruit_pose_name": ("fruit_00" if scene == "bio"
                                else "target_plant::fruit"),
            "fruit_link": ("fruit_00::fruit" if scene == "bio"
                           else "target_plant::fruit"),
            "use_sim_time": True,
        }])

    # The world takes tens of wall-seconds to load on a Tegra. check_sim waits
    # for the clock itself, but starting it into a half-built graph makes its
    # first few probes measure the loader; the delay keeps its output about the
    # simulation.
    return [bringup, TimerAction(period=12.0, actions=[checker])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="potato_arm"),
        DeclareLaunchArgument("world", default_value="",
                              description="world file (bare name or path); "
                                          "empty = the one `scene` selects. "
                                          "Passed straight to bringup, and it "
                                          "also selects the plant model and "
                                          "anchor table the static attachment "
                                          "guard checks."),
        DeclareLaunchArgument("scene", default_value="bio",
                              description="bio | bench. Kept equal to "
                                          "bringup.launch.py's default: the "
                                          "gate must check the configuration "
                                          "the bare command actually runs."),
        DeclareLaunchArgument("gui", default_value="false",
                              description="headless by default: nothing here "
                                          "needs to be looked at"),
        DeclareLaunchArgument("stereo", default_value="",
                              description="true = check the Gemini 305's "
                                          "genuine stereo pipeline too; empty "
                                          "= gemini305.yaml sim.stereo_default"),
        DeclareLaunchArgument("base", default_value="fixed",
                              description="fixed | mobile -- base mounting mode"),
        DeclareLaunchArgument("world_name", default_value="ibvs_bench",
                              description="the <world name> inside the .world "
                                          "file, which is what gz services "
                                          "are addressed by"),
        DeclareLaunchArgument("gripper_type", default_value="simple",
                              description="simple | minsight -- simple = original prismatic fingers (default); minsight = parallel sliding tactile gripper from minsight_description"),
        OpaqueFunction(function=_setup),
    ])
