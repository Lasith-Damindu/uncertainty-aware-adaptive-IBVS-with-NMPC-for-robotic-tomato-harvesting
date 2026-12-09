#!/usr/bin/env bash
# Run ONE pick-and-place episode to completion and leave its run output behind.
#
#   scripts/run_pick_place.sh                                  # bio, harvest_bench
#   scripts/run_pick_place.sh --world greenhouse_harvest.world # bio, glasshouse
#   scripts/run_pick_place.sh --timeout 900 --log /tmp/x.log
#   scripts/run_pick_place.sh -- num_fruit:=6 seed:=0          # extra launch args
#
# This exists because driving `ros2 launch` from an ad-hoc shell loop got the
# same three things wrong repeatedly, and each one cost a full run. Every
# guard below was a failure first.
#
# ---------------------------------------------------------------------------
# 1. IT TAKES AN EXCLUSIVE LOCK.
# ---------------------------------------------------------------------------
# A driver ends with a teardown, and a teardown that matches by pattern
# (`pkill -9 -f pick_place.launch.py`) cannot tell its own run from whichever
# run happens to be live when it fires. MEASURED 2026-09-03: a driver launched
# 15:26:14 reached its teardown at ~15:54 and SIGKILLed a DIFFERENT run started
# at 15:53:06, five minutes in, still in `waiting`.
#
# That failure impersonates an OOM kill -- every process reports `exit code -9`
# at once -- and it is not one: `free -m` immediately afterwards showed 26 GB
# available and swap untouched. Do not go looking at memory.
#
# Stopping the agent-side task does NOT stop the script: a `docker exec` shell
# outlives it (the development notes). The lock is what actually prevents the overlap.
#
# ---------------------------------------------------------------------------
# 2. IT TEARS DOWN ITS OWN PROCESS GROUP, NOT A PATTERN.
# ---------------------------------------------------------------------------
# The launch is started under `setsid` and killed by ITS OWN pgid, so this
# script can never kill a run it did not start. That is the structural fix for
# the failure above; the lock is the belt to its braces.
#
# ---------------------------------------------------------------------------
# 3. IT ENDS THE RUN GRACEFULLY, AND WAITS.
# ---------------------------------------------------------------------------
# `pipeline_recorder` writes from an `atexit` hook, which SIGKILL bypasses. A
# run killed with -9 produces NO run output at all: the log looks complete and
# nothing is left behind. MEASURED: this cost four runs in one session. So the
# order is SIGINT -> wait for the output directory to appear -> only then kill.
#
# ---------------------------------------------------------------------------
# Preconditions it refuses to guess about
# ---------------------------------------------------------------------------
# * ROS 2 lives ONLY inside the container; the host has /opt/ros/noetic and no
#   `ros2` at all. Sourcing setup_env.sh on the host fails into a redirected
#   log and the run dies with `ros2: command not found` while a timer runs out
#   against a launch that never started. MEASURED: ~20 wall minutes, twice.
# * A stale process from a previous run makes controller_manager never appear,
#   which presents identically to a broken model change.
#
# Exit codes: 0 ran; 2 stale processes; 3 lock held; 4 no ros2; 5 no world.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The colcon workspace is three levels above this script: <ws>/src/<repo>/scripts
WS_ROOT="${WS_ROOT:-$(cd "$HERE/../../.." && pwd)}"
SHARE="$WS_ROOT/install/ua_ibvs_sim/share/ua_ibvs_sim/worlds"

WORLD=""; SCENE="bio"; ARM="potato_arm"; TIMEOUT=1500
LOG="/tmp/pick_place_$(date +%Y%m%d_%H%M%S).log"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --world)   WORLD="$2"; shift 2 ;;
    --scene)   SCENE="$2"; shift 2 ;;
    --arm)     ARM="$2";   shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --log)     LOG="$2";   shift 2 ;;
    --)        shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1 (use -- to pass launch args)"; exit 64 ;;
  esac
done

# The lock is taken BEFORE anything is killed: a driver that is about to be
# refused must not first tear down a run that is legitimately in flight.
exec 9>/tmp/ua_pick_place.lock
flock -n 9 || {
  echo "REFUSING: another run holds /tmp/ua_pick_place.lock"
  echo "  A previous driver is still in its wait or teardown loop. Starting"
  echo "  now means its teardown will SIGKILL this run partway through."
  exit 3
}

source "$HERE/../setup_env.sh" >/dev/null 2>&1 || true
command -v ros2 >/dev/null || {
  echo "REFUSING: no \`ros2\` on PATH."
  echo "  MEASURED  : $(ls -d /opt/ros/* 2>/dev/null | tr '\n' ' ')"
  echo "  EXPECTED  : /opt/ros/humble"
  echo "  ROS 2 lives only inside the container. Run:"
  echo "      docker exec ros2_humble bash -c 'scripts/run_pick_place.sh ...'"
  exit 4
}

# A bare world name is resolved the same way bringup.launch.py resolves it, so
# this script and the launch cannot disagree about which file is meant.
if [ -n "$WORLD" ] && [ "${WORLD#*/}" = "$WORLD" ]; then
  [ -f "$SHARE/$WORLD" ] || {
    echo "REFUSING: world not found"
    echo "  TRIED    : $SHARE/$WORLD"
    echo "  AVAILABLE: $(ls "$SHARE" 2>/dev/null | grep '\.world$' | tr '\n' ' ')"
    exit 5
  }
fi

# ws_kill.sh, NOT gz_kill.sh: the latter kills the simulator and nothing else,
# leaving the ROS nodes -- including grasp_sequencer -- alive on the next run's
# graph. See its own header for what that measured.
for _ in 1 2 3; do
  bash "$HERE/ws_kill.sh" --quiet >/dev/null 2>&1
  sleep 3
  # Narrow ON PURPOSE, and matched against what THIS workspace starts. A loose
  # "ruby|spawner" matched /usr/libexec/gvfsd-trash --spawner, an unrelated
  # desktop daemon, and refused to start against an entirely empty simulator.
  # <defunct> is excluded: a zombie holds a PID and nothing else.
  STALE=$(ps -eo stat,cmd --no-headers \
          | grep -vE "grep|<defunct>|^Z" \
          | grep -cE "ros2 launch .*pick_place|/ign gazebo|controller_manager/spawner")
  [ "$STALE" = "0" ] && break
done
[ "$STALE" = "0" ] || { echo "REFUSING: $STALE stale process(es); see docs/troubleshooting.md §2"; exit 2; }

RUNS="$HOME/potato_arm_runs"
BEFORE=$(ls -d "$RUNS"/run_* 2>/dev/null | wc -l)
T0=$(date +%s)

ARGS=(scene:="$SCENE" arm:="$ARM" gui:=false rviz:=false record:=true)
[ -n "$WORLD" ] && ARGS+=(world:="$WORLD")
[ ${#EXTRA[@]} -gt 0 ] && ARGS+=("${EXTRA[@]}")

setsid ros2 launch potato_arm_bringup pick_place.launch.py "${ARGS[@]}" > "$LOG" 2>&1 &
LP=$!
PGID=$(ps -o pgid= -p $LP | tr -d ' ')
echo "launched pid $LP pgid $PGID at $(date +%H:%M:%S)"
echo "  world : ${WORLD:-<the one \`scene\` selects>}"
echo "  log   : $LOG"

# Poll for the episode's own completion marker, but ALSO notice the launch
# dying: a dead launch that is only polled for `done` burns the whole timeout.
DEADLINE=$(( T0 + TIMEOUT ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  kill -0 $LP 2>/dev/null || { echo "launch exited early -- see $LOG"; break; }
  grep -qaE "sequencer stage: (done|harvest_done)" "$LOG" && { echo "episode complete"; break; }
  sleep 3
done
# awk, not bc: `bc` is not installed in this container and the failure is
# SILENT -- the field simply comes out empty.
echo "elapsed_wall_s $(( $(date +%s) - T0 ))"

kill -INT -"$PGID" 2>/dev/null
for _ in $(seq 1 40); do
  [ "$(ls -d "$RUNS"/run_* 2>/dev/null | wc -l)" -gt "$BEFORE" ] && { echo "run output written"; break; }
  sleep 3
done
sleep 5
kill -9 -"$PGID" 2>/dev/null
bash "$HERE/ws_kill.sh" --quiet >/dev/null 2>&1

NEW=$(ls -dt "$RUNS"/run_* 2>/dev/null | head -1)
echo "DONE  run dirs $BEFORE -> $(ls -d "$RUNS"/run_* 2>/dev/null | wc -l)"
[ -n "$NEW" ] && echo "  latest: $NEW"
