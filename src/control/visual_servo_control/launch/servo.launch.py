"""Bring up ONE visual servo law against a running simulation.

    ros2 launch visual_servo_control servo.launch.py law:=ibvs
    ros2 launch visual_servo_control servo.launch.py law:=pbvs enabled:=true
    ros2 launch visual_servo_control servo.launch.py law:=hybrid

    # against the ROS 1-style position-controlled arm instead:
    ros2 launch visual_servo_control servo.launch.py law:=ibvs \
        command_interface:=position command_topic:=/arm_controller/commands

RUN ONE LAW, NEVER TWO, and never one of these alongside ua_ibvs_rl's residual
node. Two publishers on /arm_controller/commands is two controllers fighting,
and the symptom looks like an unstable gain rather than like what it is. The
launch enforces it by starting exactly one node.

It starts DISABLED by default. A controller that begins driving the instant it
is launched cannot be brought up alongside a scene that is still settling, and
every experiment gates on /sim/episode_start anyway:

    ros2 topic pub --once /ibvs_node/enable std_msgs/msg/Bool '{data: true}'

WHERE THE INTRINSICS COME FROM. /tomato_detector/camera_info_used, the
detector's OWN republished intrinsics, so the two nodes cannot disagree about
fx/cx/cy -- a disagreement there puts a constant bias in every depth-dependent
term that looks exactly like a miscalibrated camera. Same rule as
ua_ibvs_perception (D-01).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from visual_servo_core import cultivar


def _setup(context, *args, **kwargs):
    law = LaunchConfiguration("law").perform(context)
    if law not in ("ibvs", "pbvs", "hybrid"):
        raise RuntimeError(
            "law:=%r is not one of ibvs, pbvs, hybrid. Refusing to guess: "
            "launching the wrong servo law silently produces a whole "
            "condition's results under the wrong arm of the ablation." % law)

    enabled = LaunchConfiguration("enabled").perform(context).lower() \
        in ("1", "true")

    params = {"start_enabled": enabled,
              "managed_target": LaunchConfiguration("managed_target").perform(context).lower() in ("true", "1"),
              "rate": float(LaunchConfiguration("rate").perform(context)),
              "command_topic": LaunchConfiguration("command_topic").perform(context),
              # readiness T2.1: the rate ceiling on every command (command_out)
              "joint_rate_clamp": LaunchConfiguration("joint_rate_clamp").perform(context).lower()
              in ("1", "true"),
              # DART 6.12 joint-limit stick: stop commands this far off the URDF limits
              "joint_limit_margin_rad": float(
                  LaunchConfiguration("joint_limit_margin_rad").perform(context)),
              # readiness T2.2: feature-loss guard + camera-velocity saturation
              "image_guards": LaunchConfiguration("image_guards").perform(context).lower()
              in ("1", "true"),
              # readiness T3.1 (H1): per-fruit radius held for equation (3)
              "radius_hold": LaunchConfiguration("radius_hold").perform(context).lower()
              in ("1", "true"),
              # D-85: predicted radius on a clipped/occluded blob (needs radius_hold)
              "radius_predict": LaunchConfiguration("radius_predict").perform(context).lower()
              in ("1", "true"),
              # readiness T3.2 (H2): target-motion feed-forward, eq. (20)
              "feedforward": LaunchConfiguration("feedforward").perform(context).lower()
              in ("1", "true"),
              # readiness T3.6: hold a briefly unseen target on its prediction
              "target_retention": LaunchConfiguration("target_retention").perform(context).lower()
              in ("1", "true"),
              # readiness T3.4 (H3): live | replaced | gated
              "gain_mode": LaunchConfiguration("gain_mode").perform(context),
              "command_interface": LaunchConfiguration("command_interface").perform(context),
              "use_sim_time": True}
    rh_min = LaunchConfiguration("radius_hold_min_frames").perform(context)
    if rh_min:
        params["radius_hold_min_frames"] = int(rh_min)
    if law == "hybrid":
        # D-86: hybrid-only (declared by hybrid_node, not in params.PARAMS)
        params["range_fusion"] = LaunchConfiguration("range_fusion").perform(context)
    max_age = LaunchConfiguration("input_max_age_s").perform(context)
    if max_age:
        params["input_max_age_s"] = float(max_age)
    lam = LaunchConfiguration("lambda_").perform(context)
    if lam:
        params["lambda"] = float(lam)
    damp = LaunchConfiguration("damping_").perform(context)
    if damp:
        params["damping"] = float(damp)
    # ------------------------------------------------------------- SPEED
    # The three knobs that set how fast the law may drive the arm, forwarded
    # only when non-empty so the node's own declared defaults stay the single
    # baseline (params.py). See DESIGN_DECISIONS D-56 for which one binds:
    # max_joint_step x the law's ACTUAL tick rate is the effective ceiling,
    # and step_frac caps the commanded IMAGE motion per frame before either.
    for _arg, _param in (("max_joint_rate", "max_joint_rate"),
                         ("max_joint_step", "max_joint_step"),
                         ("step_frac", "step_frac"),
                         # readiness T3.3: the rest of the gain schedule (13)
                         ("lambda_0", "lambda_0"),
                         ("lambda_inf", "lambda_inf"),
                         ("lambda_dot_0", "lambda_dot_0"),
                         ("singularity_recovery_enabled", "singularity_recovery_enabled"),
                         ("singularity_recovery_gain", "singularity_recovery_gain"),
                         ("singularity_recovery_max_step", "singularity_recovery_max_step"),
                         ("target_stationary_px_s", "target_stationary_px_s"),
                         # D-69: standoff the goal pixel is placed at
                         ("pregrasp_jaw_dist_m", "pregrasp_jaw_dist_m"),
                         # D-68: Eq. (15b) limit-weighting zone
                         ("joint_limit_zone_rad", "joint_limit_zone_rad")):
        _v = LaunchConfiguration(_arg).perform(context)
        if _v:
            if _param == "singularity_recovery_enabled":
                params[_param] = _v.lower() in ("1", "true")
            else:
                params[_param] = float(_v)
    # ONLINE JACOBIAN ESTIMATION (Broyden / RLS), ibvs and hybrid only.
    # Empty keeps the node default (`none`, the analytic matrix).
    jest = LaunchConfiguration("jacobian_estimator").perform(context).strip().lower()
    if jest:
        if jest not in ("none", "broyden", "rls"):
            raise RuntimeError("jacobian_estimator:=%r is not one of none, "
                               "broyden, rls" % jest)
        if law == "pbvs" and jest != "none":
            raise RuntimeError(
                "jacobian_estimator:=%s has no effect on law:=pbvs (PBVS has no "
                "image Jacobian to correct). Refusing rather than running an "
                "ablation arm that silently ignores its own condition." % jest)
        params["jacobian_estimator"] = jest
    for _arg in ("jacobian_alpha", "jacobian_beta_reset",
                 "jacobian_innovation_max_px"):
        _v = LaunchConfiguration(_arg).perform(context)
        if _v:
            params[_arg] = float(_v)
    # THE BELIEVED FRUIT RADIUS IS LOAD-BEARING FOR IBVS. Its range comes from
    # Z = fx*R/r, so a belief that disagrees with the world scales every range
    # by the same ratio. ua_ibvs_sim's tomato_plant ships a 35 mm sphere;
    # believing the 20 mm that appears as a default elsewhere would put a 1.75x
    # error into Z and therefore into the interaction matrix. Verified against
    # the detector, which reports n ~ 1.0 per fruit at this value.
    params["fruit_radius_m"] = float(
        LaunchConfiguration("fruit_radius_m").perform(context))

    return [Node(
        package="visual_servo_control",
        executable="%s_node" % law,
        name="%s_node" % law,
        output="screen",
        parameters=[params],
        remappings=[
            ("~/detections", LaunchConfiguration("detections")),
            ("~/camera_info", LaunchConfiguration("camera_info")),
            ("~/image", LaunchConfiguration("image")),
        ],
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("law", default_value="ibvs",
                              description="ibvs | pbvs | hybrid"),
        DeclareLaunchArgument("enabled", default_value="false",
                              description="start driving immediately; normally "
                                          "false and enabled on ~/enable"),
        DeclareLaunchArgument("managed_target", default_value="false",
                              description="sequencer supplies only its locked GateBank target"),
        DeclareLaunchArgument("input_max_age_s", default_value="",
                              description="stale image/joint watchdog; empty uses active_search.yaml default"),
        DeclareLaunchArgument("rate", default_value="20.0"),
        # SPEED AND GAIN, empty = the node's own default, declared ONCE in
        # visual_servo_control/params.py (the D-56 baseline). No default is
        # restated here: the step_frac and damping values written in these
        # descriptions had gone stale (0.5 / 0.04 against 0.4 / 0.06).
        DeclareLaunchArgument("max_joint_rate", default_value="",
                              description="per-joint velocity ceiling, rad/s; "
                                          "empty keeps params.py's"),
        DeclareLaunchArgument("max_joint_step", default_value="",
                              description="per-update joint ceiling, rad; "
                                          "empty keeps params.py's"),
        DeclareLaunchArgument("step_frac", default_value="",
                              description="commanded image motion per frame as "
                                          "a fraction of the fruit radius; "
                                          "empty keeps params.py's"),
        DeclareLaunchArgument("lambda_", default_value="",
                              description="override the law's own constant gain "
                                          "(used when lambda_adaptive is off); "
                                          "empty keeps the law's own"),
        # ONLINE JACOBIAN ESTIMATION - empty = node's own default
        DeclareLaunchArgument("jacobian_estimator", default_value="",
                              description="none | broyden | rls - online correction of "
                                          "the image Jacobian (ibvs/hybrid); empty keeps none"),
        DeclareLaunchArgument("jacobian_alpha", default_value="",
                              description="Broyden step size in (0, 1]; empty keeps 0.3"),
        DeclareLaunchArgument("jacobian_beta_reset", default_value="",
                              description="reset when |D|/|J| exceeds this; empty keeps 0.5"),
        DeclareLaunchArgument("jacobian_innovation_max_px", default_value="",
                              description="skip updates whose prediction error exceeds "
                                          "this, px; empty keeps 40"),
        # readiness T3.3: the adaptive schedule (13), lambda(e) =
        # (lambda_0 - lambda_inf) exp(-lambda_dot_0 |e| / (lambda_0 - lambda_inf))
        # + lambda_inf, capped by step_frac. Candidate lambda_inf 2.0:
        # config/gain_schedule_candidates.yaml (not the default).
        DeclareLaunchArgument("lambda_0", default_value="",
                              description="schedule gain at zero error; empty keeps params.py's"),
        DeclareLaunchArgument("lambda_inf", default_value="",
                              description="schedule gain at large error; empty keeps params.py's"),
        DeclareLaunchArgument("lambda_dot_0", default_value="",
                              description="schedule slope at zero error; empty keeps params.py's"),
        DeclareLaunchArgument("damping_", default_value="",
                              description="override damped_pinv's damping k; "
                                          "empty keeps params.py's"),
        # SINGULARITY RECOVERY (Phase 7) - empty = node's own default
        DeclareLaunchArgument("singularity_recovery_enabled", default_value="",
                              description="enable null-space recovery when near-singular; "
                                          "empty keeps true"),
        DeclareLaunchArgument("singularity_recovery_gain", default_value="",
                              description="gain for recovery null-space step; empty keeps 0.5"),
        DeclareLaunchArgument("singularity_recovery_max_step", default_value="",
                              description="max joint step for recovery, rad; empty keeps 0.02"),
        DeclareLaunchArgument("target_stationary_px_s", default_value="",
                              description="target velocity threshold px/s for stationary; empty keeps 2.0"),
        DeclareLaunchArgument("detections",
                              default_value="/tomato_detector/detections"),
        DeclareLaunchArgument("camera_info",
                              default_value="/tomato_detector/camera_info_used"),
        DeclareLaunchArgument("image", default_value="/gemini305/color/image_raw"),
        # the cultivar's d_eq/2 (readiness T1.6); this default was "0.035"
        DeclareLaunchArgument("fruit_radius_m",
                              default_value=repr(cultivar.fruit_radius_m()),
                              description="the radius of the fruit in THIS "
                                          "world. Default: the cultivar's "
                                          "d_eq/2 (bio scene). The bench "
                                          "world's toy fruit is a 35 mm "
                                          "sphere: pass it explicitly there "
                                          "(pick_place does, per scene)"),
        # THE BENCHMARK'S ARM IS VELOCITY-CONTROLLED, so these default to it
        # rather than to the ROS 1 position controller these laws were written
        # against. The node verifies the choice against the live
        # controller_manager and REFUSES a contradiction -- publishing a
        # position where rad/s is expected commands ten times the arm's
        # ceiling on the first frame. See visual_servo_control/command_out.py
        # and docs/migration/ROS2_PORT.md M-23.
        DeclareLaunchArgument("command_topic",
                              default_value="/arm_velocity_controller/commands"),
        DeclareLaunchArgument("joint_rate_clamp", default_value="true"),
        DeclareLaunchArgument("joint_limit_margin_rad", default_value="0.02"),
        DeclareLaunchArgument("pregrasp_jaw_dist_m", default_value=""),
        DeclareLaunchArgument("joint_limit_zone_rad", default_value=""),
        DeclareLaunchArgument("image_guards", default_value="true"),
        DeclareLaunchArgument("radius_hold", default_value="false"),
        DeclareLaunchArgument("radius_predict", default_value="false"),
        DeclareLaunchArgument("radius_hold_min_frames", default_value="",
                              description="empty keeps params.py's 7"),
        DeclareLaunchArgument("range_fusion", default_value="switch",
                              description="hybrid only: switch | fused (D-86)"),
        DeclareLaunchArgument("feedforward", default_value="false"),
        DeclareLaunchArgument("target_retention", default_value="false"),
        DeclareLaunchArgument("gain_mode", default_value="live",
                              description="live | replaced | gated (gain_modes.py)"),
        DeclareLaunchArgument("command_interface", default_value="velocity",
                              description="velocity | position"),
        OpaqueFunction(function=_setup),
    ])
