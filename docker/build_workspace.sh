#!/usr/bin/env bash
# Build the project and its local Gazebo integration against the image underlay.
set -eo pipefail
docker_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="${TOMATO_WS:-$(cd -- "$docker_dir/.." && pwd)}"
# Interactive containers have already sourced the image overlay. Drop its
# discovery paths before selecting packages for a fresh build.
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH
source "$docker_dir/ros_setup.sh"
python3 "$docker_dir/verify_dependencies.py"
command -v colcon >/dev/null || { echo "ERROR: colcon is not installed." >&2; exit 1; }
cd "$workspace_dir"
export GZ_VERSION=fortress
export IGNITION_VERSION=fortress
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

# Explicit discovery prevents partial local ros2_control / parameter-library
# checkouts from shadowing the complete, mutually compatible image packages.
project_paths=(src/bringup src/common src/control src/evaluation src/interfaces
               src/learning src/perception src/sim)
for path in "${project_paths[@]}" src/ros_gz src/gz_ros2_control; do
    [[ -d "$path" ]] || { echo "ERROR: missing source directory: $workspace_dir/$path" >&2; exit 1; }
done
package_names="$(colcon list --base-paths "${project_paths[@]}" --names-only)"
[[ -n "$package_names" ]] || { echo "ERROR: no project packages discovered." >&2; exit 1; }
mapfile -t project_packages <<< "$package_names"

# Separate outputs also make this safe in a bind mount containing older builds.
# --packages-up-to lets colcon order all source dependencies; test/demo packages
# from the vendored Gazebo repositories are not deployment targets.
colcon --log-base log-humble build \
    --base-paths "${project_paths[@]}" src/ros_gz src/gz_ros2_control \
    --build-base build-humble --install-base install-humble \
    --parallel-workers "${COLCON_PARALLEL_WORKERS:-2}" \
    --packages-up-to "${project_packages[@]}" ros_gz_sim ros_gz_bridge ros_gz_image \
        gz_ros2_control \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF "$@"
source install-humble/local_setup.bash
python3 "$docker_dir/verify_dependencies.py" --workspace
echo "Build complete. Source $workspace_dir/install-humble/local_setup.bash after the Humble underlay."
