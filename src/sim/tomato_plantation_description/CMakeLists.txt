cmake_minimum_required(VERSION 3.8)
project(tomato_plantation_description)

find_package(ament_cmake REQUIRED)

# Everything here is data: URDF/xacro, meshes, the biophysics table, launch
# files and the generators that produce the URDFs. Installed to share/ so that
# `$(find-pkg-share tomato_plantation_description)` resolves the same way from
# a launch file, from RViz and from a spawn call.
install(DIRECTORY urdf meshes config launch scripts
        DESTINATION share/${PROJECT_NAME})

ament_package()
