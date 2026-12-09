"""The ROS 2 nodes that run the visual servo laws.

The maths they run lives in `visual_servo_core` (interaction matrices, camera
Jacobian, tracking) and `potato_arm_kinematics` (FK/IK, jaw geometry), neither
of which imports ROS. This package is the thin ROS layer on top: parameters,
topics, the once-per-frame gate, and the safety projection.

    ibvs_node   image-based: the error lives in the IMAGE, range from radius
    pbvs_node   position-based: the error lives in 3D, range from stereo depth

Run ONE of them, or ua_ibvs_rl's residual node -- never two. Two publishers on
/arm_controller/commands is two controllers fighting, and the symptom looks
like an unstable gain rather than like what it is.

Ported from ROS 1 potato_arm_sim/scripts; see docs/migration/ROS2_PORT.md M-22.
"""
