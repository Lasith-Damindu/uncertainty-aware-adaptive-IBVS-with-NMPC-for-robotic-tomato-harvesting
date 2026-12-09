cmake_minimum_required(VERSION 3.8)
project(potato_arm_description)

find_package(ament_cmake REQUIRED)

# Everything here is data. `package://potato_arm_description/meshes/...` in the
# URDF resolves through the ament index once this is installed, which is why
# the directory names are preserved rather than flattened.
install(DIRECTORY urdf meshes rviz config
        DESTINATION share/${PROJECT_NAME})

install(PROGRAMS scripts/urdf_limits_from_ticks.py
        DESTINATION lib/${PROJECT_NAME})

ament_package()
