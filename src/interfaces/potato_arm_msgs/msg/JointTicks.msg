# Raw PCA9685 tick values, one per physical servo channel.
#
# Channel order matches robot_arm_controller.ino's SERVO_LIMITS array, which
# is also the index you would type into the Arduino Serial Monitor:
#   0 base_z   1 base_y   2 shoulder_y   3 elbow_y   4 wrist_rot   5 gripper
#
# Published to potato_arm_control/serial_arm_driver_node's ~tick_command this
# BYPASSES the kinematics entirely -- it is the ROS equivalent of typing
# "<channel> <tick>" into the Serial Monitor, which is how the tick-to-angle
# calibration is measured.
#
# Set a field to NaN to leave that channel untouched. Zero is a legal tick for
# base_z (its range is -10..500), so zero cannot be used to mean "no change".

float32 base_z
float32 base_y
float32 shoulder_y
float32 elbow_y
float32 wrist_rot
float32 gripper
