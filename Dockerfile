# syntax=docker/dockerfile:1

# ============================================================
# BUILD ARGS
# ============================================================
ARG ROS_DISTRO=humble
ARG BASE_IMAGE=ros:${ROS_DISTRO}-ros-base

# ============================================================
# STAGE 1: DEPENDENCY BASE (apt + rosdep)
# ============================================================
FROM ${BASE_IMAGE} AS deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions python3-rosdep python3-vcstool \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ros2_ws

# Copy ONLY package.xml files for rosdep resolution (maximizes cache reuse)
COPY src/common/visual_servo_core/package.xml src/common/visual_servo_core/package.xml
COPY src/common/potato_arm_kinematics/package.xml src/common/potato_arm_kinematics/package.xml
COPY src/interfaces/potato_arm_msgs/package.xml src/interfaces/potato_arm_msgs/package.xml
COPY src/interfaces/ua_ibvs_msgs/package.xml src/interfaces/ua_ibvs_msgs/package.xml
COPY src/control/visual_servo_control/package.xml src/control/visual_servo_control/package.xml
COPY src/bringup/potato_arm_bringup/package.xml src/bringup/potato_arm_bringup/package.xml
COPY src/perception/tomato_detector/package.xml src/perception/tomato_detector/package.xml
COPY src/evaluation/harvest_eval/package.xml src/evaluation/harvest_eval/package.xml
COPY src/sim/ua_ibvs_sim/package.xml src/sim/ua_ibvs_sim/package.xml
COPY src/control/ua_ibvs_control/package.xml src/control/ua_ibvs_control/package.xml
COPY src/perception/ua_ibvs_perception/package.xml src/perception/ua_ibvs_perception/package.xml
COPY src/sim/harvest_gazebo_plugins/package.xml src/sim/harvest_gazebo_plugins/package.xml
COPY src/sim/tomato_plantation_description/package.xml src/sim/tomato_plantation_description/package.xml
COPY src/sim/potato_arm_description/package.xml src/sim/potato_arm_description/package.xml

# Install system dependencies via rosdep
RUN . /opt/ros/${ROS_DISTRO}/setup.sh && \
    apt-get update && \
    rosdep update && \
    rosdep install --from-paths src --ignore-src -r -y && \
    rm -rf /var/lib/apt/lists/*

# ============================================================
# STAGE 2: DEVELOPMENT ENVIRONMENT
# ============================================================
FROM deps AS dev
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gdb ccache python3-pip python3-pytest \
    ros-${ROS_DISTRO}-ament-lint-auto \
    ros-${ROS_DISTRO}-launch-testing-ament-cmake \
    ros-${ROS_DISTRO}-rviz2 ros-${ROS_DISTRO}-rqt-graph \
    ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

ENV CCACHE_DIR=/ccache CC="ccache gcc" CXX="ccache g++"

COPY src/ src/
COPY ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]

# ============================================================
# STAGE 3: BUILD WORKSPACE
# ============================================================
FROM deps AS build
COPY src/ src/
RUN . /opt/ros/${ROS_DISTRO}/setup.sh && \
    colcon build \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
      --event-handlers console_direct+ \
      --parallel-workers $(nproc)

# ============================================================
# STAGE 4: RUNTIME (minimal production image)
# ============================================================
FROM ros:${ROS_DISTRO}-ros-core AS runtime
ARG ROS_DISTRO=humble
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-yaml ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /ros2_ws/install /ros2_ws/install

# Non-root user with device group access
RUN groupadd -r rosuser && \
    useradd -r -g rosuser -G video,dialout -m -s /bin/bash rosuser

USER rosuser
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

COPY ros_entrypoint.sh /ros_entrypoint.sh
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["ros2", "launch", "potato_arm_bringup", "pick_place.launch.py", "tomato_layout:=near_arm"]