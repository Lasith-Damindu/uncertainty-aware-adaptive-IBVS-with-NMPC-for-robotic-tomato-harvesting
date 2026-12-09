# Environment for the tomato harvesting workspace. ROS 2 Humble + Gazebo Fortress.
#
#   source /home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/setup_env.sh
#
# Sourcing this is idempotent, safe to put in ~/.bashrc, and safe under
# `set -u` -- every guard reads ${VAR:-} rather than ${VAR}. That is not
# pedantry: a benchmark driver that opens with `set -euo pipefail` and sources
# this file died on its first line with "IGN_GAZEBO_RESOURCE_PATH: unbound
# variable", before printing anything, because the case guards expanded a
# path variable that is unset on a fresh shell.
#
# WHY EACH LINE IS HERE. Every one of these was a failure first: with none of
# them set the simulator loads a world with no plants, ros2_control cannot find
# its hardware plugin, and every ROS node waits forever for a clock that is
# being published on the other side of an unbridged transport.

# --------------------------------------------------------------------------
# 1. The overlay chain, innermost last.
# --------------------------------------------------------------------------
# /opt/ros/humble    the distribution
# ~/ros2_ws/install  EVERYTHING else: this project's packages and the
#                    upstream ones built from source (no arm64 Humble binaries
#                    exist for ros_gz_* or gz_ros2_control).
#
# ONE workspace, ONE install tree. uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting sits inside ~/ros2_ws/src, so
# ~/ros2_ws is the workspace; building it separately produced two installed
# copies of every package and both ended up on the path. See
# the README (Workspace layout).
_UA_WS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_WS="$(cd -- "${_UA_WS}/../.." && pwd)"
source "${_UA_WS}/scripts/require_ros2_env.sh" || { return 1 2>/dev/null || exit 1; }

# `set -u` is relaxed ACROSS THESE TWO LINES ONLY, then restored to whatever
# the caller had. Neither /opt/ros/humble/setup.bash nor a colcon-generated
# install/setup.bash is written to survive `set -u` -- the ROS one fails on
# line 8 with "AMENT_TRACE_SETUP_FILES: unbound variable". Since this file is
# sourced by benchmark drivers that quite reasonably run under
# `set -euo pipefail`, it absorbs that rather than making every caller do it.
_ua_had_u=0
case "$-" in *u*) _ua_had_u=1 ;; esac
set +u

# The CALLER's ROS_LOCALHOST_ONLY, captured before ROS is sourced, because
# sourcing ROS destroys it: /opt/ros/humble ships
# share/ros_environment/environment/1.ros_localhost_only.dsv, which is
# `set-if-unset;ROS_LOCALHOST_ONLY;0`. So after ROS the variable is ALWAYS
# already "0", a `${ROS_LOCALHOST_ONLY:-1}` in section 4 can never fire, and
# the localhost-only default this file documents silently never applied.
#
# The capture is only trustworthy in a shell that has NOT already sourced ROS.
# The container's ~/.bashrc sources /opt/ros/humble/setup.bash on line 118 and
# this file on line 130, so by the time we get here in an interactive shell the
# "0" on offer is ROS's, not the user's, and capturing it pins 0 forever. So:
# a preloaded ROS means capture nothing.
#
# AMENT_PREFIX_PATH is the test for "ROS has been sourced in this shell".
# NOT ROS_DISTRO: this container's image sets ROS_DISTRO=humble as a Docker
# ENV, so it is already "humble" in a shell that has sourced nothing at all,
# and testing it would discard a genuine caller preference on every run.
# AMENT_PREFIX_PATH is empty in a fresh `docker exec` and non-empty the moment
# /opt/ros/humble/setup.bash has run.
#
# UA_LOCALHOST_ONLY is the unambiguous override -- nothing else writes it, so
# it works from any shell, preloaded or not.
_ua_localhost_pref=""
[ -z "${AMENT_PREFIX_PATH:-}" ] && _ua_localhost_pref="${ROS_LOCALHOST_ONLY:-}"

source /opt/ros/humble/setup.bash
# Load only this overlay; do not replay parent workspaces captured by an old build.
[ -f "${_WS}/install/local_setup.bash" ] && source "${_WS}/install/local_setup.bash"
[ "${_ua_had_u}" = "1" ] && set -u
unset _ua_had_u

# --------------------------------------------------------------------------
# 1b. Prune prefix paths that no longer exist.
# --------------------------------------------------------------------------
# colcon reads AMENT_PREFIX_PATH / CMAKE_PREFIX_PATH / COLCON_PREFIX_PATH out of
# the ENVIRONMENT, and warns once per dead entry:
#
#   colcon.colcon_ros.prefix_path.ament WARNING The path '.../install/<pkg>'
#   in the environment variable AMENT_PREFIX_PATH doesn't exist
#
# A shell that was opened BEFORE a prefix was deleted keeps carrying it for as
# long as that shell lives, so cleaning the disk does not clean the terminal
# you are sitting in. That is exactly how a batch of 21 of these warnings came
# back after the source of them had already been removed.
#
# So this is idempotent self-healing rather than a one-off cleanup: every entry
# that is not a directory is dropped, and duplicates are collapsed, each time
# this file is sourced. Sourcing it in a stale shell repairs that shell.
#
# It is deliberately limited to the three prefix variables colcon complains
# about. PYTHONPATH and LD_LIBRARY_PATH are NOT touched: a dead entry there is
# harmless, and they legitimately contain things that are not directories.
_ua_prune_prefix() {
  local _var="$1" _cur _out="" _entry
  eval "_cur=\${${_var}:-}"
  [ -z "${_cur}" ] && return 0
  local _oldifs="$IFS"
  IFS=':'
  for _entry in ${_cur}; do
    [ -z "${_entry}" ] && continue
    [ -d "${_entry}" ] || continue
    case ":${_out}:" in
      *":${_entry}:"*) ;;
      *) _out="${_out:+${_out}:}${_entry}" ;;
    esac
  done
  IFS="$_oldifs"
  if [ -n "${_out}" ]; then
    export "${_var}=${_out}"
  else
    unset "${_var}"
  fi
}

for _v in AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH; do
  _ua_prune_prefix "${_v}"
done
unset _v

# --------------------------------------------------------------------------
# 2. Where Gazebo looks for models.
# --------------------------------------------------------------------------
# This is what makes `model://tomato_plant` in worlds/ibvs_bench.world resolve.
# Without it Fortress loads the world with the ground, the lights and NO PLANTS,
# and says so only at verbosity 4 -- so the symptom is an acceptance check that
# reports a camera pointing at nothing rather than a missing-file error.
#
# The INSTALLED copy is used, not the source tree: that is what the launch
# files and `$(find-pkg-share)` resolve to, and having the two differ is how a
# model edit comes to be tested in one place and shipped from another.
_UA_MODELS="${_WS}/install/ua_ibvs_sim/share/ua_ibvs_sim/models"
if [ -d "${_UA_MODELS}" ]; then
  case ":${IGN_GAZEBO_RESOURCE_PATH:-}:" in
    *":${_UA_MODELS}:"*) ;;
    *) export IGN_GAZEBO_RESOURCE_PATH="${_UA_MODELS}${IGN_GAZEBO_RESOURCE_PATH:+:${IGN_GAZEBO_RESOURCE_PATH}}" ;;
  esac
fi

# ...and the SHARE ROOTS of packages whose MESHES a description references.
# A URDF says `package://potato_arm_description/meshes/base_link.stl`; the SDF
# conversion rewrites that to `model://potato_arm_description/...`, which
# Fortress resolves only along this path. Without it the arm spawns with no
# geometry and the log fills with "Unable to find file with URI".
for _pkg in potato_arm_description tomato_plantation_description; do
  _root="${_WS}/install/${_pkg}/share"
  if [ -d "${_root}/${_pkg}" ]; then
    case ":${IGN_GAZEBO_RESOURCE_PATH:-}:" in
      *":${_root}:"*) ;;
      *) export IGN_GAZEBO_RESOURCE_PATH="${_root}${IGN_GAZEBO_RESOURCE_PATH:+:${IGN_GAZEBO_RESOURCE_PATH}}" ;;
    esac
  fi
done
unset _pkg _root

# --------------------------------------------------------------------------
# 3. Where Gazebo looks for SYSTEM PLUGINS.
# --------------------------------------------------------------------------
# ign_ros2_control ships libign_ros2_control-system.so in its own install lib
# directory, which Fortress does not search. Without this the model spawns, the
# joints exist, and no controller_manager ever appears -- which presents as
# "the arm does not move" with nothing in the log to explain it.
_GZC_LIB="${_WS}/install/gz_ros2_control/lib"
if [ -d "${_GZC_LIB}" ]; then
  case ":${IGN_GAZEBO_SYSTEM_PLUGIN_PATH:-}:" in
    *":${_GZC_LIB}:"*) ;;
    *) export IGN_GAZEBO_SYSTEM_PLUGIN_PATH="${_GZC_LIB}${IGN_GAZEBO_SYSTEM_PLUGIN_PATH:+:${IGN_GAZEBO_SYSTEM_PLUGIN_PATH}}" ;;
  esac
fi

# --------------------------------------------------------------------------
# 4. DDS.
# --------------------------------------------------------------------------
# ROS_DOMAIN_ID isolates this workspace's graph from anything else on the
# network. Two people running experiments on one subnet with the same domain
# will silently share topics, and a stray second publisher on
# /arm_controller/command is two controllers fighting.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

# Keep DDS off the network entirely unless something asks for it. Every node in
# this workspace is on one machine, and localhost-only removes multicast
# discovery -- which is both faster to come up and impossible to cross-talk on.
# If a run really is distributed, export UA_LOCALHOST_ONLY=0 -- from anywhere,
# including ~/.bashrc. Exporting ROS_LOCALHOST_ONLY=0 also still works, but
# ONLY from a shell that has not sourced ROS yet; see section 1 for why that
# restriction exists and why this reads _ua_localhost_pref rather than the
# live variable.
export ROS_LOCALHOST_ONLY="${UA_LOCALHOST_ONLY:-${_ua_localhost_pref:-1}}"
unset _ua_localhost_pref

# Fast DDS is the Humble default and is what everything here was tested
# against. Stated rather than assumed, because a machine with Cyclone installed
# can pick it up from a stale export and change the QoS behaviour underneath a
# sensor topic.
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

# --------------------------------------------------------------------------
# 5. Logging.
# --------------------------------------------------------------------------
# The container bind-mounts the workspace but not ~/.ros. Keep new launch
# logs in that shared workspace so the initiating failure survives container
# teardown and can be inspected alongside build logs. Honour caller overrides.
export ROS_LOG_DIR="${ROS_LOG_DIR:-${_WS}/log/ros2}"
# Unbuffered, so a node's last words before a crash actually reach the log.
export RCUTILS_LOGGING_BUFFERED_STREAM=0
# One line per message with the node name and severity, which is what makes a
# multi-node launch log readable at all.
export RCUTILS_CONSOLE_OUTPUT_FORMAT="[{severity}] [{name}]: {message}"

# --------------------------------------------------------------------------
# 6. Convenience
# --------------------------------------------------------------------------
alias ua-ws="cd ${_UA_WS}"
alias ua-build="( cd ${_WS} && colcon build --symlink-install )"
alias ua-check="ros2 launch ua_ibvs_sim check.launch.py"
alias ua-bench="ros2 launch ua_ibvs_sim ibvs_bench.launch.py"

ua-env() {
  echo "ROS_DISTRO                     ${ROS_DISTRO}"
  echo "ROS_DOMAIN_ID                  ${ROS_DOMAIN_ID}"
  echo "ROS_LOCALHOST_ONLY             ${ROS_LOCALHOST_ONLY}"
  echo "RMW_IMPLEMENTATION             ${RMW_IMPLEMENTATION}"
  echo "ROS_LOG_DIR                    ${ROS_LOG_DIR}"
  echo "IGN_GAZEBO_RESOURCE_PATH       ${IGN_GAZEBO_RESOURCE_PATH}"
  echo "IGN_GAZEBO_SYSTEM_PLUGIN_PATH  ${IGN_GAZEBO_SYSTEM_PLUGIN_PATH}"
  echo "workspace                      ${_WS}  (sources in ${_UA_WS})"
}
