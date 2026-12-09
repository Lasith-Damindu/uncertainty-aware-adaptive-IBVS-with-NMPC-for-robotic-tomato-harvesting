"""uncertainty_node on top of an already-running sim.

    ros2 launch ua_ibvs_sim bringup.launch.py            # terminal 1
    ros2 launch ua_ibvs_perception uncertainty.launch.py # terminal 2

With detector:=true (the default) it brings up its OWN copy of the shared
tomato detector, which is what you want when running standalone. Set
detector:=false to attach to a detector another launch already started - two
copies would both render and both publish, and the second one buys nothing but
load on a Jetson that is already renderer-bound at 6 Hz.

THIS LAUNCH STARTS NO CONTROLLER AND COMMANDS NO JOINT. It is pure observation:
detections in, VisualFeatures out. Nothing it does can move the arm, which is
why it is safe to run alongside an existing servo experiment.

WHERE THE INTRINSICS COME FROM
==============================
/tomato_detector/camera_info_used, i.e. the detector's OWN republished
intrinsics - not /gemini305/color/camera_info. Reading them from the detector
guarantees the two nodes cannot disagree about fx/cx/cy, and a disagreement
there puts a constant bias in every depth-dependent term that looks exactly
like a miscalibrated camera.

(Under Gazebo Classic the depth camera plugin never published CameraInfo on
this rig - measured, 0 messages in 15 s with a live subscriber - so
camera_info_node synthesised it. Under Gazebo Fortress the gz Sensors system
does publish camera_info and ros_gz_bridge carries it, but the detector still
republishes what it actually used, which is the number that matters. See
docs/ua_ibvs/DESIGN_DECISIONS.md D-01 and docs/migration/ROS2_PORT.md M-12.)

WHICH DEPTH (DESIGN_DECISIONS D-55)
===================================
/gemini305/depth/image_perturbed, the camera's PERCEPTION depth: stereo-matched
with stereo:=true, the render's depth through depth_perturb otherwise.
depth_perturb is started by ibvs_bench.launch.py and pick_place.launch.py; this
launch does not start it. The renderer's ground truth,
/gemini305/depth_gt/image_raw, is a reference for instruments and is not wired
into perception here.

The depth floor defaults to the Gemini 305's operating minimum range, READ from
potato_arm_description/config/gemini305.yaml when this file is loaded.

ROS 2 port note: a ROS 1 `<remap from="~image" to="..."/>`
becomes a (private-topic, target) pair in `remappings`, and `$(eval 2.0 *
arg('fruit_radius_m'))` has no launch-XML equivalent here, so the doubling is
done in Python where it is readable.
"""
from launch import LaunchDescription
from visual_servo_core import cultivar
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from visual_servo_core.vs_common import load_camera_spec


def generate_launch_description():
    camera = load_camera_spec()
    detector = LaunchConfiguration("detector")
    fruit_radius_m = LaunchConfiguration("fruit_radius_m")
    depth_min_m = LaunchConfiguration("depth_min_m")
    assignment = LaunchConfiguration("assignment")
    gain_mode = LaunchConfiguration("gain_mode")

    uncertainty_yaml = PathJoinSubstitution(
        [FindPackageShare("ua_ibvs_perception"), "config", "uncertainty.yaml"])

    args = [
        DeclareLaunchArgument(
            "detector", default_value="true",
            description="start a detector too; false = attach to one already running"),
        # The cultivar's d_eq/2 (readiness T1.6), the fruit of the harvest
        # scenes. This default was 0.035 m, the radius of the toy sphere in the
        # bench world's tomato_plant (models/tomato_plant/model.sdf); pass that
        # explicitly when running against the bench world. A believed radius
        # that disagrees with the world puts a proportional error into every
        # Z = fx*R/r the servo law computes.
        DeclareLaunchArgument("fruit_radius_m",
                              default_value=repr(cultivar.fruit_radius_m())),
        # The 1-sigma SPREAD of that prior, which is what sets sigma_Z on the
        # radius branch and therefore how much the inverse-variance fusion
        # trusts it. It is a launch argument for the same reason the radius is:
        # the bench world ships ONE 35 mm sphere (a near-exact prior) while the
        # bio scene's 18 anchors span 10.8-23.0 mm (sd 3.5 mm), and a launch
        # that knows the scene must be able to say so. ibvs_bench.launch.py
        # passes both.
        DeclareLaunchArgument("fruit_radius_sigma_m", default_value="0.004"),
        DeclareLaunchArgument(
            "r_obs_min_m", default_value="0.020",
            description="GATE_RADIUS lower bound on the MEASURED fruit radius"),
        DeclareLaunchArgument(
            "r_obs_max_m", default_value="0.050",
            description="GATE_RADIUS upper bound; the shipped world's fruit is "
                        "35 mm, so the shared 32 mm default refuses all of it"),
        DeclareLaunchArgument(
            "depth_min_m",
            default_value=str(camera["range"]["operating_min_m"]),
            description="stereo depth floor; defaults to the Gemini 305's "
                        "operating minimum from gemini305.yaml"),
        DeclareLaunchArgument(
            "depth_max_m",
            default_value=str(camera["range"]["operating_max_m"]),
            description="stereo depth ceiling; defaults to the Gemini 305's "
                        "operating maximum from gemini305.yaml"),
        DeclareLaunchArgument(
            "assignment", default_value="greedy",
            description="greedy | hungarian -- the D-13 ablation flag"),
        DeclareLaunchArgument(
            "gain_mode", default_value="linear",
            description="linear | exponential -- separate claims, separate flags"),
        DeclareLaunchArgument(
            "depth_max_skew_s", default_value="0.20",
            description="largest image-to-depth stamp difference still counted "
                        "as one observation. 0.06 assumes the two streams "
                        "share stamps exactly, which they did under Gazebo "
                        "Classic (72/72) but do NOT under Fortress -- see "
                        "docs/migration/ROS2_PORT.md M-24"),
    ]

    detector_node = Node(
        condition=IfCondition(detector),
        package="tomato_detector",
        executable="tomato_detector_node",
        name="tomato_detector",
        output="screen",
        remappings=[
            ("~/image", "/gemini305/color/image_raw"),
            ("~/camera_info", "/gemini305/color/camera_info"),
            ("~/depth", "/gemini305/depth/image_perturbed"),
        ],
        parameters=[{
            # A LaunchConfiguration substitutes to a STRING. Without an
            # explicit value_type the node would be handed "0.05" where it
            # declared a double, and rclpy rejects the type change at startup.
            #
            # THE NAMES MATTER AND THE OLD ONES WERE WRONG. The ROS 1 launch
            # passed `fruit_diameter_m` and `depth_min_m`; the detector reads
            # `fruit_radius_m` and `z_min_m`. Neither override reached
            # anything, so `depth_min_m:=0.20` never moved the stereo floor and
            # the fruit size was whatever the default happened to be. ROS 2
            # does not complain about an override for a parameter that is never
            # declared, so this stayed silent through the port until the gate
            # was traced blob by blob. See ROS2_PORT.md M-25.
            "fruit_radius_m": ParameterValue(fruit_radius_m, value_type=float),
            "base_frame": "base_link",
            "z_min_m": ParameterValue(depth_min_m, value_type=float),
            "z_max_m": ParameterValue(LaunchConfiguration("depth_max_m"),
                                      value_type=float),
            # THE BELIEVABLE-RADIUS WINDOW MUST MATCH THE WORLD IN FRONT OF IT.
            # GATE_RADIUS accepts a blob only when its MEASURED physical radius
            # R_obs = r_px * Z / fx falls inside this window, which is what
            # makes the gate scale-free. The shared defaults (8..32 mm) come
            # from the plantation scene, whose fruit span 10.8..23.0 mm.
            # ua_ibvs_sim's own tomato_plant ships a 35 mm sphere, so every
            # fruit measured 34..36 mm and every one was correctly refused:
            # `tracks=3 accepted=0%`. The gate was right; the window was
            # describing a different orchard. See ROS2_PORT.md M-25.
            "r_obs_min_m": ParameterValue(
                LaunchConfiguration("r_obs_min_m"), value_type=float),
            "r_obs_max_m": ParameterValue(
                LaunchConfiguration("r_obs_max_m"), value_type=float),
            "depth_max_skew_s": ParameterValue(
                LaunchConfiguration("depth_max_skew_s"), value_type=float),
            "use_sim_time": True,
        }],
    )

    uncertainty_node = Node(
        package="ua_ibvs_perception",
        executable="uncertainty_node",
        name="uncertainty_node",
        output="screen",
        remappings=[
            ("~/detections", "/tomato_detector/detections"),
            ("~/camera_info", "/tomato_detector/camera_info_used"),
            ("~/depth", "/gemini305/depth/image_perturbed"),
        ],
        parameters=[
            # Every tunable lives in this file. No magic numbers in the node.
            uncertainty_yaml,
            # Launch args override the YAML, so an ablation sweep can flip one
            # flag from the command line without editing a config file. In ROS 2
            # later entries in this list win.
            {
                "fruit_radius_m": ParameterValue(fruit_radius_m, value_type=float),
                "fruit_radius_sigma_m": ParameterValue(
                    LaunchConfiguration("fruit_radius_sigma_m"),
                    value_type=float),
                "assignment": ParameterValue(assignment, value_type=str),
                "gain_mode": ParameterValue(gain_mode, value_type=str),
                # The stereo branch must not look below the floor the detector
                # is already applying, or the two disagree about what "no
                # depth" means.
                "depth_floor_m": ParameterValue(depth_min_m, value_type=float),
                # WAS MISSING, and nothing said so. detector_node below sets
                # it and uncertainty.yaml does not carry it, so this node alone
                # ran on WALL CLOCK inside a use_sim_time pipeline at RTF 0.135
                # -- every throttle_duration_sec and every create_timer in it
                # was firing on a clock running 7x faster than the simulation
                # it was describing. Its dt is taken from message stamps, which
                # is the only reason the tracker survived it.
                "use_sim_time": True,
            },
        ],
    )

    return LaunchDescription(args + [detector_node, uncertainty_node])
