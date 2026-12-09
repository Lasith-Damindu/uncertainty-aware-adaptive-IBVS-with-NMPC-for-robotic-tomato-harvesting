#!/bin/bash
set -e

# Source ROS2 underlay
source /opt/ros/${ROS_DISTRO}/setup.bash

# Source workspace overlay if it exists
if [ -f /ros2_ws/install/setup.bash ]; then
    source /ros2_ws/install/setup.bash
fi

# Ensure DDS config is available
export CYCLONEDDS_URI=${CYCLONEDDS_URI:-file:///cyclonedds.xml}
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-/fastdds.xml}

exec "$@"