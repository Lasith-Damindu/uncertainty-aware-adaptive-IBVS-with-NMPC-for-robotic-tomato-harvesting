#!/bin/bash
# Run the acceptance check (ua_ibvs_sim check.launch.py) once, from the HOST,
# against the workspace built from this repository, with the simulation hygiene of the
# real-world-readiness plan:
#   - refuse to start while any simulator or workspace ROS process is alive;
#   - the launch runs in its own process group inside ros2_humble;
#   - stopped with SIGINT to that group once the checker prints its summary
#     (check.launch.py does not shut itself down), SIGKILL only after a grace;
#   - tegrastats logged every 2 s on the host;
#   - afterwards, verify nothing it started is left running.
#
#   run_acceptance.sh <out_dir> [launch args...]      e.g. base:=mobile
#
# Exit: the checker's verdict line decides (0 = all passed, 1 = some failed),
# 2 = refused to start, 3 = no verdict within the wall budget.
set -u
OUT=${1:?usage: run_acceptance.sh <out_dir> [launch args...]}; shift
ARGS="gui:=false $*"
WALL_BUDGET_S=${WALL_BUDGET_S:-2400}     # budget only; results are sim-time checks
GRACE_S=30
C=ros2_humble
FIX="${UA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"   # same path inside ros2_humble
mkdir -p "$OUT"
LOG=$OUT/launch.log; META=$OUT/meta.txt; PIDF=$OUT/launch.pgid

live() {  # simulator or workspace launch processes still running (not zombies)
  docker exec $C bash -c "ps -eo pid,stat,cmd --no-headers | awk '\$2 !~ /Z/' \
    | grep -E 'ign gazebo|[r]uby .*gz|ros2 launch|check_sim|parameter_bridge|robot_state_publisher' \
    | grep -v grep" 2>/dev/null
}

if [ -n "$(live)" ]; then
  echo "REFUSED: simulator/ROS processes alive:"; live; exit 2
fi

{
  echo "date_start: $(date -Iseconds)"
  echo "code_rev: $(git -C $FIX rev-parse HEAD) dirty=$(git -C $FIX status --porcelain --untracked-files=no | grep -v -E ' (generate_parameter_library|src/gz_ros2_control|src/ros2_control)$' | wc -l)"
  echo "launch: ros2 launch ua_ibvs_sim check.launch.py $ARGS"
  echo "env: $FIX/setup_env.sh"
  echo "cpu_governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) min=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) max=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)"
  echo "clocks: $( [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)" ] && echo 'min==max (locked?)' || echo 'clocks not locked')"
  echo "container_pid1: $(docker exec $C ps -p 1 -o cmd --no-headers)"
  echo "zombies_before: $(docker exec $C bash -c 'ps -eo stat --no-headers | grep -c Z')"
} > "$META"

tegrastats --interval 2000 --logfile "$OUT/tegrastats.log" &
TEG=$!

# setsid: the launch leads its own process group, so one signal reaches every
# node it started and nothing else. -w is required: under `docker exec` the
# caller already leads a process group, so setsid FORKS, and without -w the
# exec returns at once and this script reads it as "the launch ended"
# (MEASURED 2026-10-29: the first run was stopped after 16 s with no verdict).
docker exec $C bash -c "source $FIX/setup_env.sh >/dev/null 2>&1 \
  && exec setsid -w bash -c 'echo \$\$ > $PIDF; exec ros2 launch ua_ibvs_sim check.launch.py $ARGS'" \
  > "$LOG" 2>&1 &
DEXEC=$!

t0=$(date +%s); verdict=""
while :; do
  verdict=$(grep -m1 -oE '=== [0-9]+/[0-9]+ checks passed, [0-9]+ inconclusive ===' "$LOG")
  [ -n "$verdict" ] && break
  kill -0 $DEXEC 2>/dev/null || break
  [ $(( $(date +%s) - t0 )) -ge "$WALL_BUDGET_S" ] && break
  sleep 5
done
sleep 5   # let the checker finish printing its failure list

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

leftover=$(live)
{
  echo "date_end: $(date -Iseconds)"
  echo "wall_s: $(( $(date +%s) - t0 ))"
  echo "verdict: ${verdict:-NONE}"
  echo "leftover_processes: $( [ -n "$leftover" ] && echo "$leftover" | wc -l || echo 0)"
  echo "zombies_after: $(docker exec $C bash -c 'ps -eo stat --no-headers | grep -c Z')"
} >> "$META"
[ -n "$leftover" ] && { echo "LEFTOVER after stop:"; echo "$leftover"; } | tee -a "$META"

grep -E '\[(PASS|FAIL)\]' "$LOG" | sed -E 's/^\[check_sim-[0-9]+\] *//' > "$OUT/checks.txt"
cat "$META"
[ -z "$verdict" ] && exit 3
echo "$verdict" | grep -qE '=== ([0-9]+)/\1 checks' && exit 0 || exit 1
