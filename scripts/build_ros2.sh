#!/usr/bin/env bash
# Build the single outer workspace, without sourcing a previously built overlay.
set -eo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_dir="$(cd -- "$repo_dir/../.." && pwd)"
if [ "$(basename "$(dirname "$repo_dir")")" != src ]; then
    echo "ERROR: expected this repository under <workspace>/src." >&2
    exit 1
fi
python3 "$repo_dir/scripts/check_ros2_workspace.py" "$workspace_dir"
source "$repo_dir/scripts/require_ros2_env.sh"
source /opt/ros/humble/setup.bash
command -v colcon >/dev/null || { echo "ERROR: colcon is not installed." >&2; exit 1; }
cd "$workspace_dir"
# Limit default resource consumption on the Jetson. Caller may override workers.
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
colcon build --symlink-install --parallel-workers 2 "$@"
