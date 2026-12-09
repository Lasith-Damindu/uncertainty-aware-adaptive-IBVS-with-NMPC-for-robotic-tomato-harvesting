cmake_minimum_required(VERSION 3.8)
project(ua_mobile_base)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

# Install config files
install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

# Install URDF/xacro files
install(DIRECTORY urdf
  DESTINATION share/${PROJECT_NAME}
)

# Install launch files. The package ships none yet, and git does not track an
# empty directory, so a clean clone has no launch/ and an unconditional
# install(DIRECTORY launch) fails the build (MEASURED 2026-10-29, T0.3).
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/launch)
  install(DIRECTORY launch
    DESTINATION share/${PROJECT_NAME}
  )
endif()

ament_package()