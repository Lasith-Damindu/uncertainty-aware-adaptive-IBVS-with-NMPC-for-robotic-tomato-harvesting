# Source this file from Bash. Support binary and source-installed Humble images.
# Do not source a previous workspace's setup file while building.
_tomato_ros_setup="${ROS_UNDERLAY_SETUP:-}"
if [[ -z "$_tomato_ros_setup" ]]; then
    for _tomato_candidate in /opt/ros/humble/setup.bash /opt/ros/humble/install/setup.bash; do
        if [[ -f "$_tomato_candidate" ]]; then
            _tomato_ros_setup="$_tomato_candidate"
            break
        fi
    done
fi
if [[ ! -f "$_tomato_ros_setup" ]]; then
    echo "ERROR: ROS 2 Humble underlay not found. Set ROS_UNDERLAY_SETUP to its setup.bash." >&2
    return 1
fi
# Generated ROS setup scripts are not safe under nounset.
_tomato_nounset=0
case "$-" in *u*) _tomato_nounset=1; set +u ;; esac
source "$_tomato_ros_setup"
_tomato_setup_status=$?
if [[ "$_tomato_nounset" == 1 ]]; then set -u; fi
if [[ "$_tomato_setup_status" != 0 || "${ROS_DISTRO:-}" != humble ]]; then
    echo "ERROR: failed to source a ROS 2 Humble underlay: $_tomato_ros_setup" >&2
    return 1
fi
unset _tomato_ros_setup _tomato_candidate _tomato_nounset _tomato_setup_status
