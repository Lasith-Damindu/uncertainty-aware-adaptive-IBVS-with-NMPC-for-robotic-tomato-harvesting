cmake_minimum_required(VERSION 3.8)
project(ua_ibvs_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/VisualFeatures.msg"
  "msg/ServoState.msg"
  "msg/Fruit.msg"
  "msg/FruitArray.msg"
  "msg/ScheduledGain.msg"
  # The carry weld's interface. A SERVICE, not a topic: attaching is a
  # request with an outcome the caller must not miss, and a dropped
  # publish here would leave the sequencer carrying nothing while
  # believing it had a fruit. See ua_ibvs_sim/grasp_attach_node.py.
  "srv/AttachFruit.srv"
  # Reachability check service (Phase 2)
  "srv/CheckReachable.srv"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
