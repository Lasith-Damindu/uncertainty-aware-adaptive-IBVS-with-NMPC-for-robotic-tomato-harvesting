#!/bin/bash
# One Gazebo episode of pick_place.launch.py, from the HOST, against the
# workspace built from this repository, with the hygiene of the readiness plan (report Sec. VI-B):
#   - refuse while any simulator or workspace ROS process is alive;
#   - launch + rosbag + occlusion meter in ONE process group (episode_inner.sh);
#   - end when the sequencer logs stage done/harvest_done, when it dies, or at
#     the wall budget; stop with SIGINT to that group (the recorder writes its
#     workbook, the bag closes), SIGKILL only after a grace period;
#   - tegrastats every 2 s on the host;
#   - resumable: an episode whose meta.txt already has a date_end is skipped.
#
#   run_episode.sh <out_dir> [pick_place args...]
# Exit: 0 ended on a sequencer stage, 3 wall budget hit, 4 sequencer died,
#       2 refused, 5 skipped (already done).
# Run from a private COPY: bash reads a script as it executes, so editing this
# file during a run changed the running driver (MEASURED 2026-10-30,
# T3/S36_place_seed2: syntax error at the end, episode left running).
# The repository root, fixed BEFORE the copy (the copy lives in /tmp).
export UA_REPO="${UA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
if [ -z "${RUN_EPISODE_COPY:-}" ]; then
  _copy=$(mktemp /tmp/run_episode_copy.XXXXXX.sh) && cp "$0" "$_copy" && RUN_EPISODE_COPY=1 exec bash "$_copy" "$@"
fi
set -u
OUT=${1:?usage: run_episode.sh <out_dir> [pick_place args...]}; shift
# Absolute: the bag reindex below runs from /tmp inside the container, and a
# relative OUT made it fail (MEASURED 2026-10-29, T2/P2_check_seed2).
OUT=$(realpath -m "$OUT")
ARGS=("gui:=false" "rviz:=false" "out_dir:=$OUT/workbook" "$@")
WALL_BUDGET_S=${WALL_BUDGET_S:-7200}
GRACE_S=${GRACE_S:-60}
C=ros2_humble
FIX=$UA_REPO     # same path inside the ros2_humble container (docker_ros2.sh mounts it 1:1)

if [ -f "$OUT/meta.txt" ] && grep -q '^date_end:' "$OUT/meta.txt"; then
  echo "SKIP: $OUT already complete"; exit 5
fi
mkdir -p "$OUT"
LOG=$OUT/launch.log; META=$OUT/meta.txt; PIDF=$OUT/episode.pgid

live() {
  docker exec $C bash -c "ps -eo pid,stat,cmd --no-headers | awk '\$2 !~ /Z/' \
    | grep -E 'ign gazebo|ros2 launch|ros2 bag|parameter_bridge|robot_state_publisher|occlusion_meter' \
    | grep -v grep" 2>/dev/null
}
if [ -n "$(live)" ]; then
  echo "REFUSED: simulator/ROS processes alive:"; live; exit 2
fi
rm -rf "$OUT/bag"   # a half-written bag from an interrupted attempt
# Stale FastDDS shared-memory segments from killed runs broke two bring-ups on
# 2026-10-29 (home_pose never got a list_controllers reply). Nothing is running
# (checked above), and `fastdds shm clean` removes only segments whose owners
# are dead.
SHM_CLEAN=$(docker exec $C bash -c 'source /opt/ros/humble/setup.bash && fastdds shm clean 2>&1 | tr "\n" " "')

{
  echo "date_start: $(date -Iseconds)"
  echo "code_rev: $(git -C $FIX rev-parse HEAD) dirty=$(git -C $FIX status --porcelain --untracked-files=no | grep -v -E ' (generate_parameter_library|src/gz_ros2_control|src/ros2_control)$' | wc -l)"
  echo "launch: ros2 launch potato_arm_bringup pick_place.launch.py ${ARGS[*]}"
  echo "env: $FIX/setup_env.sh"
  g=/sys/devices/system/cpu/cpu0/cpufreq
  echo "cpu_governor: $(cat $g/scaling_governor) min=$(cat $g/scaling_min_freq) max=$(cat $g/scaling_max_freq)"
  echo "clocks: $( [ "$(cat $g/scaling_min_freq)" = "$(cat $g/scaling_max_freq)" ] && echo 'min==max (locked)' || echo 'clocks not locked')"
  echo "container_pid1: $(docker exec $C ps -p 1 -o cmd --no-headers)"
  echo "zombies_before: $(docker exec $C bash -c 'ps -eo stat --no-headers | grep -c Z')"
  echo "fastdds_shm_clean: $SHM_CLEAN"
} > "$META"

tegrastats --interval 2000 --logfile "$OUT/tegrastats.log" &
TEG=$!

# -w: under docker exec the caller already leads a process group, so setsid
# forks; without -w the exec returns at once (see run_acceptance.sh).
# readiness T5.3: EPISODE_RMW=cyclonedds runs every process of the episode on
# CycloneDDS with iceoryx shared memory (scripts/cyclonedds_shm.xml); default
# fastdds = the RMW every result so far was produced with.
RMW_ENV=()
if [ "${EPISODE_RMW:-fastdds}" = "cyclonedds" ]; then
  RMW_ENV=(-e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e CYCLONEDDS_URI=file://$FIX/scripts/cyclonedds_shm.xml)
fi
echo "rmw: ${EPISODE_RMW:-fastdds}" >> "$META"
docker exec "${RMW_ENV[@]}" -e UA_REPO="$FIX" $C setsid -w bash $FIX/scripts/episode_inner.sh "$OUT" "$PIDF" "${ARGS[@]}" > "$LOG" 2>&1 &
DEXEC=$!

t0=$(date +%s); end=""; guarded=""
while :; do
  # Readiness T1.7: once the pipeline is up (the sequencer has reached its
  # first search), check no runtime node subscribes to simulator ground truth.
  if [ -z "$guarded" ] && grep -q 'sequencer stage: blob_search' "$LOG"; then
    guarded=1
    ORACLE=$(grep -q 'target_source:=oracle' <<<"${ARGS[*]}" && echo --allow-oracle)
    docker exec "${RMW_ENV[@]}" $C bash -c "source $FIX/setup_env.sh >/dev/null 2>&1 && ros2 run ua_ibvs_sim ground_truth_guard $ORACLE" > "$OUT/ground_truth_guard.log" 2>&1
    echo "ground_truth_guard: rc=$? $(tail -1 "$OUT/ground_truth_guard.log")" >> "$META"
  fi
  if grep -qE 'sequencer stage: (harvest_done|done)\b' "$LOG"; then end="stage $(grep -oE 'sequencer stage: (harvest_done|done)\b' "$LOG" | tail -1)"; rc=0; break; fi
  # harvest_all:=false ends in _finish(), which logs the verdict but never a
  # done stage (MEASURED 2026-10-29, G1' seed 0 idled after its FAIL line).
  if grep -qE 'grasp_sequencer\]: sequencer: [A-Z0-9_]+ \| (SUCCESS|FAIL) \|' "$LOG" && grep -qE 'harvest_all:=false' <<<"${ARGS[*]}"; then end="result $(grep -oE 'sequencer: [A-Z0-9_]+ \| (SUCCESS|FAIL)' "$LOG" | tail -1)"; rc=0; break; fi
  if grep -qE 'process has died .*grasp_sequencer' "$LOG"; then end="grasp_sequencer died"; rc=4; break; fi
  # The launch aborts itself when the controllers cannot start (e.g.
  # CLOCK_NOT_ADVANCING: /clock never reached ROS); without this the driver
  # waited out its whole wall budget (MEASURED 2026-10-29, after a host reboot).
  if grep -aqE 'CONTROLLER_STARTUP_FAILED|controller-dependent startup stopped' "$LOG"; then
    end="controller startup failed: $(grep -aoE 'CONTROLLER_STARTUP_FAILED: [A-Z_]+' "$LOG" | head -1)"; rc=4; break; fi
  if ! kill -0 $DEXEC 2>/dev/null; then end="episode group exited"; rc=4; break; fi
  if [ $(( $(date +%s) - t0 )) -ge "$WALL_BUDGET_S" ]; then end="wall budget ${WALL_BUDGET_S}s"; rc=3; break; fi
  sleep 10
done
sleep 15   # let the sequencer publish its summary and the recorder flush

PGID=$(cat "$PIDF" 2>/dev/null)
if [ -n "$PGID" ]; then
  docker exec $C kill -INT -- -"$PGID" 2>/dev/null
  for _ in $(seq $GRACE_S); do
    docker exec $C bash -c "ps -eo pgid,stat --no-headers | awk '\$1==$PGID && \$2 !~ /Z/' | grep -q ." || break
    sleep 1
  done
  if docker exec $C bash -c "ps -eo pgid,stat --no-headers | awk '\$1==$PGID && \$2 !~ /Z/' | grep -q ."; then
    echo "stop: SIGINT grace ${GRACE_S}s expired, SIGKILL to group $PGID" >> "$META"
    docker exec $C kill -KILL -- -"$PGID" 2>/dev/null
  else
    echo "stop: SIGINT to group $PGID, clean" >> "$META"
  fi
fi
wait $DEXEC 2>/dev/null
kill $TEG 2>/dev/null; wait $TEG 2>/dev/null

# The recorder sometimes exits on SIGINT without writing metadata.yaml (seen
# twice on 2026-10-29); the .db3 is intact, so rebuild the index and say so.
if [ -d "$OUT/bag" ] && [ ! -f "$OUT/bag/metadata.yaml" ]; then
  docker exec $C bash -c "source /opt/ros/humble/setup.bash && cd /tmp && ros2 bag reindex $OUT/bag -s sqlite3" >/dev/null 2>&1
  echo "bag_reindexed: metadata.yaml was missing after stop; rebuilt ($( [ -f "$OUT/bag/metadata.yaml" ] && echo ok || echo FAILED))" >> "$META"
fi

leftover=$(live)
{
  echo "end_reason: $end"
  echo "wall_s: $(( $(date +%s) - t0 ))"
  echo "leftover_processes: $( [ -n "$leftover" ] && echo "$leftover" | wc -l || echo 0)"
  echo "zombies_after: $(docker exec $C bash -c 'ps -eo stat --no-headers | grep -c Z')"
  echo "date_end: $(date -Iseconds)"
} >> "$META"
[ -n "$leftover" ] && { echo "LEFTOVER after stop:"; echo "$leftover"; } | tee -a "$META"
cat "$META"
exit $rc
