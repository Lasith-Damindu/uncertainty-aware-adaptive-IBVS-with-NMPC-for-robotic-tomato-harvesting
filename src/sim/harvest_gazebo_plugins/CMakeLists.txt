cmake_minimum_required(VERSION 3.10)
project(harvest_gazebo_plugins)
find_package(ament_cmake REQUIRED)
find_package(ignition-gazebo6 REQUIRED)
find_package(ignition-plugin1 REQUIRED COMPONENTS register)
find_package(ignition-transport11 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ros_gz_bridge REQUIRED)
find_package(tf2_msgs REQUIRED)
add_library(harvest_gripper_joint SHARED src/GripperJoint.cc)
target_compile_features(harvest_gripper_joint PUBLIC cxx_std_17)
target_compile_options(harvest_gripper_joint PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(harvest_gripper_joint
  ignition-gazebo6::ignition-gazebo6
  ignition-plugin1::register ignition-transport11::ignition-transport11)
install(TARGETS harvest_gripper_joint LIBRARY DESTINATION lib)

# fruit_field pedicel_plugin:=harvest (default) loads this per fruit; upstream
# restores Fortress DetachableJoint and the node-side break check.
add_library(harvest_pedicel_break SHARED src/PedicelBreak.cc)
target_compile_features(harvest_pedicel_break PUBLIC cxx_std_17)
target_compile_options(harvest_pedicel_break PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(harvest_pedicel_break
  ignition-gazebo6::ignition-gazebo6
  ignition-plugin1::register ignition-transport11::ignition-transport11)
install(TARGETS harvest_pedicel_break LIBRARY DESTINATION lib)

# Only target_source:=oracle launches this bridge; the standard bridge is unchanged.
add_executable(oracle_pose_bridge src/OraclePoseBridge.cc)
target_compile_features(oracle_pose_bridge PUBLIC cxx_std_17)
target_compile_options(oracle_pose_bridge PRIVATE -Wall -Wextra -Wpedantic)
ament_target_dependencies(oracle_pose_bridge rclcpp ros_gz_bridge tf2_msgs)
target_link_libraries(oracle_pose_bridge ignition-transport11::ignition-transport11)
install(TARGETS oracle_pose_bridge RUNTIME DESTINATION lib/${PROJECT_NAME})

# D-106: persistent weld-command publisher (gz_services WeldPublisher)
add_executable(weld_command_publisher src/WeldCommandPublisher.cc)
target_compile_features(weld_command_publisher PUBLIC cxx_std_17)
target_compile_options(weld_command_publisher PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(weld_command_publisher ignition-transport11::ignition-transport11)
install(TARGETS weld_command_publisher RUNTIME DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_oracle_pose_stamp test/test_oracle_pose_stamp.cc)
  target_include_directories(test_oracle_pose_stamp PRIVATE src)
  ament_target_dependencies(test_oracle_pose_stamp ros_gz_bridge tf2_msgs)
  ament_add_gtest(test_pedicel_envelope test/test_pedicel_envelope.cc)
  target_include_directories(test_pedicel_envelope PRIVATE src)
endif()
ament_package()
