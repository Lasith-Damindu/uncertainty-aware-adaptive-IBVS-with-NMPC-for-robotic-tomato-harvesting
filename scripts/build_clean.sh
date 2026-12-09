#!/usr/bin/env bash
# Fresh, isolated output trees; old build/install artifacts are preserved.
set -eo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_dir="$(cd -- "$repo_dir/../.." && pwd)"
source "$repo_dir/scripts/require_ros2_env.sh"
source /opt/ros/humble/setup.bash
bash "$repo_dir/scripts/check_env.sh" --underlay-only
profile="${UA_BUILD_PROFILE:-harvest_verified}"
if [[ ! "$profile" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'ERROR: UA_BUILD_PROFILE must contain only letters, digits, _ and -.' >&2
    exit 1
fi
build="$workspace_dir/build/$profile"
install="$workspace_dir/install/$profile"
if [[ -e "$build" || -e "$install" ]]; then
    echo "ERROR: fresh build requires absent output directories: $build and $install." >&2
    echo 'Use build_incremental.sh or choose a new UA_BUILD_PROFILE.' >&2
    exit 1
fi
cd "$workspace_dir"
# Use colcon's actual source paths: recursive rosdep on src also scans stale
# nested install trees and can fail on their dangling package.xml symlinks.
paths="$(colcon list --paths-only)"
if [[ -z "$paths" ]]; then
    echo 'ERROR: colcon discovered no source packages.' >&2
    exit 1
fi
mapfile -t packages <<< "$paths"
rosdep install --from-paths "${packages[@]}" --ignore-src --rosdistro humble -y
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
colcon build --symlink-install --parallel-workers 2 \
    --build-base "$build" --install-base "$install" "$@"
echo "Build complete. In each runtime terminal: source $install/setup.bash"
