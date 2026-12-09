#!/bin/bash
# Docker wrapper using existing ros2_humble container with built workspace
# Usage: ./docker_ros2.sh [build|launch|test|exec|bash|gz|kill-gz] [args...]

set -eo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-ros2_humble}"
WORKSPACE="${WORKSPACE:-/home/jetson/ros2_ws}"
REPO="${REPO:-$WORKSPACE/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting}"
EXEC_OPTIONS=()
if [[ -t 0 && -t 1 ]]; then
    EXEC_OPTIONS=(-it)
fi

run_in_workspace() {
    docker exec "${EXEC_OPTIONS[@]}" "$CONTAINER_NAME" bash -c '
        source "$1/setup_env.sh" || exit
        shift
        exec "$@"
    ' docker_ros2 "$REPO" "$@"
}

case "${1:-bash}" in
    build)
        shift
        echo "Building workspace in $CONTAINER_NAME..."
        docker exec "${EXEC_OPTIONS[@]}" "$CONTAINER_NAME" bash -c '
            source /opt/ros/humble/setup.bash || exit
            cd "$1" || exit
            shift
            export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
            exec colcon build --symlink-install --parallel-workers 2 \
                --packages-ignore backward_ros hardware_interface_testing "$@"
        ' docker_ros2 "$WORKSPACE" "$@"
        ;;

    launch)
        shift
        echo "Launching in $CONTAINER_NAME: ros2 launch $*"
        run_in_workspace ros2 launch "$@"
        ;;

    test)
        shift
        echo "Running acceptance test in $CONTAINER_NAME..."
        run_in_workspace ros2 run ua_ibvs_sim check_sim "$@"
        ;;

    exec)
        shift
        echo "Executing in $CONTAINER_NAME: $*"
        run_in_workspace "$@"
        ;;

    bash)
        echo "Opening bash in $CONTAINER_NAME..."
        run_in_workspace bash
        ;;

    gz)
        echo "Starting Gazebo headless in $CONTAINER_NAME..."
        run_in_workspace ign gazebo -s -r -v 3 "$REPO/src/sim/ua_ibvs_sim/worlds/ibvs_bench.world"
        ;;

    kill-gz)
        echo "Killing Gazebo processes..."
        docker exec "$CONTAINER_NAME" "$REPO/scripts/gz_kill.sh"
        ;;

    *)
        echo "Usage: $0 {build|launch|test|exec|bash|gz|kill-gz} [args...]"
        echo ""
        echo "Commands:"
        echo "  build                - Build workspace inside container"
        echo "  launch PKG LAUNCH [ARGS] - Run ros2 launch"
        echo "  test                 - Run check_sim acceptance test"
        echo "  exec CMD             - Run arbitrary command with workspace sourced"
        echo "  bash                 - Open interactive bash with workspace sourced"
        echo "  gz                   - Start Gazebo server headless"
        echo "  kill-gz              - Kill all Gazebo processes"
        exit 1
        ;;
esac
