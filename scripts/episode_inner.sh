#!/bin/bash
# Runs INSIDE ros2_humble, as the leader of its own process group (started by
# run_episode.sh through `setsid -w`). Everything an episode needs is a child of
# this shell, so one SIGINT to the group stops the launch, the bag and the
# occlusion meter together, and the bag gets to close its file.
#
#   episode_inner.sh <out_dir> <pgid_file> [pick_place args...]
# Run from a private COPY: bash reads a script as it executes, so editing this
# file during a run changed the running driver (MEASURED 2026-10-30,
# T3/S36_place_seed2: syntax error at the end, episode left running).
if [ -z "${EPISODE_INNER_COPY:-}" ]; then
  _copy=$(mktemp /tmp/episode_inner_copy.XXXXXX.sh) && cp "$0" "$_copy" && EPISODE_INNER_COPY=1 exec bash "$_copy" "$@"
fi
OUT=$1; PIDF=$2; shift 2
echo $$ > "$PIDF"
# NOT under set -u: colcon's setup.bash reads COLCON_TRACE unset and aborts the
# shell (MEASURED 2026-10-29: the first E0' attempt died here in 26 s).
# UA_REPO is passed in by run_episode.sh (docker exec -e UA_REPO=...): this
# script runs from a /tmp copy, so it cannot find the repository from $0.
source "${UA_REPO:?UA_REPO not set}/setup_env.sh" >/dev/null 2>&1 || { echo "setup_env.sh failed" >&2; exit 1; }
set -u

# readiness T5.3: CycloneDDS with shared memory needs the iceoryx RouDi daemon
# (run_episode.sh EPISODE_RMW=cyclonedds sets RMW_IMPLEMENTATION and the URI)
if [ "${RMW_IMPLEMENTATION:-}" = "rmw_cyclonedds_cpp" ]; then
  iox-roudi > "$OUT/iox_roudi.log" 2>&1 &
  sleep 2
fi

# Everything except image payloads and the all-entity pose stream (both large
# and not used by any metric). /clock is kept: metrics map receive time to sim
# time through it.
ros2 bag record -a -s sqlite3 -o "$OUT/bag" \
  -x '.*(/image_raw|/image_perturbed|/image_rect|/image$|/image_mm|/image_delayed|/mask_image|/compressed|/points|/disparity|/debug_image|/overlay|link_poses_all).*' \
  > "$OUT/bag_record.log" 2>&1 &

OCCL_CSV="$OUT/occlusion.csv" ros2 run ua_ibvs_sim occlusion_meter \
  --ros-args -p use_sim_time:=true > "$OUT/occlusion_meter.log" 2>&1 &

ros2 launch potato_arm_bringup pick_place.launch.py "$@" &
wait
