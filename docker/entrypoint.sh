#!/usr/bin/env bash
set -eo pipefail
docker_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$docker_dir/ros_setup.sh"
workspace_dir="${TOMATO_WS:-/opt/tomato_ws}"
if [[ -f "$workspace_dir/install-humble/local_setup.bash" ]]; then
    source "$workspace_dir/install-humble/local_setup.bash"
    # Resolve installed paths, including the share roots used by model:// URIs.
    for package in ua_ibvs_sim potato_arm_description tomato_plantation_description; do
        package_prefix="$(ros2 pkg prefix "$package")"
        resource_path="$package_prefix/share"
        if [[ "$package" == ua_ibvs_sim ]]; then
            resource_path="$package_prefix/share/ua_ibvs_sim/models:$resource_path"
        fi
        export IGN_GAZEBO_RESOURCE_PATH="$resource_path${IGN_GAZEBO_RESOURCE_PATH:+:$IGN_GAZEBO_RESOURCE_PATH}"
    done
    for package in gz_ros2_control harvest_gazebo_plugins; do
        package_prefix="$(ros2 pkg prefix "$package")"
        export IGN_GAZEBO_SYSTEM_PLUGIN_PATH="$package_prefix/lib${IGN_GAZEBO_SYSTEM_PLUGIN_PATH:+:$IGN_GAZEBO_SYSTEM_PLUGIN_PATH}"
    done
fi
exec "$@"
