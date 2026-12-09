cmake_minimum_required(VERSION 3.8)
project(potato_arm_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ArmStatus.msg"
  "msg/JointTicks.msg"
  "msg/PotatoDetection.msg"
  "msg/PotatoDetectionArray.msg"
  "srv/ComputeIK.srv"
  "srv/PickAndPlace.srv"
  "srv/PlanTrajectory.srv"
  "srv/SortByColor.srv"
  "action/GraspPotato.action"
  DEPENDENCIES std_msgs geometry_msgs trajectory_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
