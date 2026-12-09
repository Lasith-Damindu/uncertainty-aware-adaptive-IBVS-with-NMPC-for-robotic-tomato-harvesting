#!/usr/bin/env bash
set -eo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_dir="$(cd -- "$repo_dir/../.." && pwd)"
source "$repo_dir/scripts/require_ros2_env.sh"
source /opt/ros/humble/setup.bash
bash "$repo_dir/scripts/check_env.sh" --underlay-only
profile="${UA_BUILD_PROFILE:-harvest_verified}"
if [[ ! "$profile" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'ERROR: invalid UA_BUILD_PROFILE.' >&2
    exit 1
fi
if [[ ! -d "$workspace_dir/build/$profile" ]]; then
    echo 'ERROR: run build_clean.sh first.' >&2
    exit 1
fi
cd "$workspace_dir"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
colcon build --symlink-install --parallel-workers 2 \
    --build-base "$workspace_dir/build/$profile" \
    --install-base "$workspace_dir/install/$profile" "$@"
