cmake_minimum_required(VERSION 3.8)
project(minsight_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf meshes launch rviz config worlds
        DESTINATION share/${PROJECT_NAME})

ament_package()
