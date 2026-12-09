#!/usr/bin/env bash
# Provision the supported binary distribution without GitHub or rosdep downloads.
set -eo pipefail
source /etc/os-release
if [[ "${ID:-}" != ubuntu || "${VERSION_CODENAME:-}" != jammy ]]; then
    echo "ERROR: Humble apt dependencies require Ubuntu 22.04 (jammy)." >&2
    echo "Use ros:humble-ros-base-jammy, or a fully provisioned image with INSTALL_SYSTEM_DEPS=0." >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg
curl --fail --show-error --location --retry 3 \
    https://packages.osrfoundation.org/gazebo.gpg \
    -o /usr/share/keyrings/gazebo-archive-keyring.gpg
printf 'deb [arch=%s signed-by=/usr/share/keyrings/gazebo-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable jammy main\n' \
    "$(dpkg --print-architecture)" > /etc/apt/sources.list.d/gazebo-stable.list

# The official ROS image supplies the signed ROS apt source and key. In
# particular, do not replace it with a Focal source or fetch a key from GitHub.
apt-get update
apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config python3-colcon-common-extensions \
    python3-numpy python3-opencv python3-openpyxl python3-scipy python3-yaml \
    ignition-fortress libignition-gazebo6-dev libignition-plugin-dev \
    libignition-transport11-dev libignition-msgs8-dev libignition-math6-dev \
    libgflags-dev libyaml-cpp-dev libeigen3-dev \
    ros-humble-ros2-control ros-humble-ros2-controllers \
    ros-humble-controller-manager-msgs ros-humble-joint-state-broadcaster \
    ros-humble-generate-parameter-library \
    ros-humble-rosidl-default-generators ros-humble-rosidl-default-runtime \
    ros-humble-ros2launch ros-humble-rviz2 ros-humble-xacro \
    ros-humble-joint-state-publisher ros-humble-joint-state-publisher-gui \
    ros-humble-robot-state-publisher ros-humble-urdf ros-humble-urdfdom-py \
    ros-humble-tf2-ros ros-humble-tf2-msgs ros-humble-vision-msgs \
    ros-humble-image-transport ros-humble-stereo-image-proc \
    xvfb xauth libgl1-mesa-dri libgl1-mesa-glx
rm -rf /var/lib/apt/lists/*
