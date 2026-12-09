# Sourced guard shared by setup_env.sh and build_ros2.sh.
# Reject a mixed environment before sourcing anything or changing output trees.
if [ "${ROS_VERSION:-2}" != "2" ] ||
   [ "${ROS_DISTRO:-humble}" != "humble" ] ||
   [ -n "${ROS_ROOT:-}" ] || [ -n "${ROS_PACKAGE_PATH:-}" ]; then
    echo "ERROR: ROS 2 Humble requires a clean shell; a different ROS environment is already loaded." >&2
    return 1
fi
case ":${CMAKE_PREFIX_PATH:-}:${AMENT_PREFIX_PATH:-}:${COLCON_PREFIX_PATH:-}:${PYTHONPATH:-}:${LD_LIBRARY_PATH:-}:" in
    *"/opt/ros/noetic"*|*"/opt/ros/melodic"*|*"/devel:"*|*"/devel/"*)
        echo "ERROR: ROS 1/devel paths found. Open a clean Humble container shell before building or launching." >&2
        return 1 ;;
esac
if [ ! -r /opt/ros/humble/setup.bash ]; then
    echo "ERROR: /opt/ros/humble/setup.bash is missing. Run this in the ROS 2 Humble container." >&2
    return 1
fi
