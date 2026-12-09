#!/bin/bash
# Kill EVERYTHING this workspace starts: the Gazebo server, the ROS launches,
# and any orphaned workspace node left behind by a killed launch.
#
# WHY THIS IS A FILE AND NOT A ONE-LINER. `pkill -f <pattern>` matches the
# command line of the shell that is running it, so
#     bash -c 'pkill -f measure_convergence'
# kills itself before it kills anything else -- exit 144, no output, nothing
# cleaned up. That has now happened twice in this workspace. Keeping the
# patterns inside a script file means the invoking command line is just
# `bash ws_kill.sh`, which matches none of them. The script also refuses to
# kill itself, its own shell, or its parent.
#
# WHY IT EXISTS AT ALL. `TaskStop`/killing a driver script does NOT kill the
# `ros2 launch` children it spawned. MEASURED: after stopping one run's driver
# there were still 3 /ibvs_node, 4 publishers on
# /arm_velocity_controller/commands and 6 measure_convergence processes alive,
# all of them on the same ROS_DOMAIN_ID as the NEXT run -- i.e. a second law
# commanding the arm while a benchmark was being recorded. Any number measured
# in that state is worthless.
#
# Usage:  bash scripts/ws_kill.sh [--quiet]
set -u
SELF=$$
QUIET="${1:-}"

say() { [ "$QUIET" = "--quiet" ] || echo "$@"; }

# Gazebo first: gz_kill.sh already knows the Fortress server is a `ruby`
# process and that `pkill -f "ign gazebo"` is a foot-gun.
bash "$(dirname "$0")/gz_kill.sh" || true

# THIS LIST IS THE WHOLE POINT OF THE SCRIPT, AND IT WENT STALE ONCE.
# It was written for the ibvs/pbvs bench pipeline and never updated when
# pick_place.launch.py arrived, so it carried `ibvs_node` and `pbvs_node` but
# NOT `hybrid_node` -- which is the DEFAULT method -- and neither
# `grasp_sequencer` nor `home_pose`. Every SIGKILLed pick_place run therefore
# left a live sequencer commanding the arm while this script printed
# "ws_kill: done".
#
# MEASURED 2026-09-03, one hour into a session: FOUR /grasp_sequencer and FOUR
# /home_pose nodes on one graph, three of each orphaned with ppid 1 and alive
# for 59, 44 and 17 minutes. Four sequencers were publishing to
# /arm_velocity_controller/commands and /gripper_controller/commands at once.
# The duplicate showed up in the run output as each stage recorded TWICE with
# DIFFERENT values (close at t=21.412 lateral 0.0462 and t=21.438 lateral
# 0.0463) -- two sequencers each computing their own nearest fruit. Any number
# measured in that state is worthless.
#
# ppid 1 is the reason they survive: this container's init is `sleep infinity`
# and never reaps, so a reparented node runs until something names it.
#
# WHEN YOU ADD A NODE TO A LAUNCH FILE, ADD IT HERE.
PATTERNS=(
  "ros2 launch ua_ibvs_sim"
  "ros2 launch visual_servo_control"
  "ros2 launch ua_ibvs_perception"
  "ros2 launch potato_arm_bringup"
  "ros2 launch ua_ibvs_rl"
  "measure_convergence"
  "ibvs_node"
  "pbvs_node"
  "hybrid_node"
  "residual_policy_node"
  "grasp_sequencer"
  "home_pose"
  "target_randomizer"
  "disturbance_manager"
  "depth_perturb"
  "camera_info_node"
  "tomato_detector"
  "uncertainty_node"
  "fruit_field"
  "grasp_attach_node"
  "abscission_node"
  "fruit_ground_truth"
  "tactile_node"
  "pipeline_recorder"
  "detection_markers"
  "check_sim"
  # THE STEREO CHAIN (D-55) AND THE VIEWER. Found MISSING 2026-09-18 by
  # diffing this list against the `executable=` names the launch files
  # actually start -- which is the check this file's own header asks for and
  # which nothing was doing. stereo:=true starts three more nodes and
  # rviz:=true starts a fourth, and none of the four was named here, so a
  # hard-killed run left them alive exactly the way the four
  # robot_state_publishers in the note above were left alive. `disparity_node`
  # is stereo_image_proc's, not ours; it still has to be named to be killed.
  "stereo_info_node"
  "disparity_node"
  "disparity_to_depth"
  "rviz2"
  "parameter_bridge"
  "robot_state_publisher"
  "controller_manager/spawner"
  # D-98: weld-state watchers (grasp_attach_node, abscission) are `ign topic -e`
  # process groups on the per-fruit grip / fruit state topics
  "topic -e -t /grip/"
)

# Collect first, kill second: killing while iterating changes what pgrep sees.
VICTIMS=""
for pat in "${PATTERNS[@]}"; do
  for pid in $(pgrep -f -- "$pat" 2>/dev/null); do
    # Never the script, its shell, or its parent.
    [ "$pid" = "$SELF" ] && continue
    [ "$pid" = "$PPID" ] && continue
    case " $VICTIMS " in *" $pid "*) continue ;; esac
    VICTIMS="$VICTIMS $pid"
  done
done

if [ -z "${VICTIMS// /}" ]; then
  say "ws_kill: nothing left to kill"
  exit 0
fi

say "ws_kill: TERM ->$VICTIMS"
for pid in $VICTIMS; do kill -TERM "$pid" 2>/dev/null; done
sleep 5

STILL=""
for pid in $VICTIMS; do
  kill -0 "$pid" 2>/dev/null && STILL="$STILL $pid"
done
if [ -n "${STILL// /}" ]; then
  say "ws_kill: still up, KILL ->$STILL"
  for pid in $STILL; do kill -KILL "$pid" 2>/dev/null; done
  sleep 2
fi

# An ORPHAN (ppid 1) is the dangerous case: its launch is already gone, so
# nothing else will ever clean it up, and it is invisible in any check that
# looks for the launch rather than for the node. Name them.
# ZOMBIES DO NOT COUNT. A killed node becomes <defunct> here and stays, because
# this container's init never reaps -- it holds a PID and nothing else: no DDS
# participant, no publisher, no subscription. Only a live (non-Z) survivor can
# corrupt a run, and treating zombies as survivors would make this warning fire
# on every single normal shutdown, which is how a real warning gets ignored.
ORPH=""
for pat in "${PATTERNS[@]}"; do
  for pid in $(pgrep -f -- "$pat" 2>/dev/null); do
    [ "$pid" = "$SELF" ] && continue
    [ "$pid" = "$PPID" ] && continue
    st=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ')
    case "$st" in Z*|"") continue ;; esac
    ORPH="$ORPH $pid"
  done
done
if [ -n "${ORPH// /}" ]; then
  say "ws_kill: WARNING -- still alive after KILL:$ORPH"
  for pid in $ORPH; do say "  $(ps -o pid=,ppid=,cmd= -p $pid 2>/dev/null | cut -c1-120)"; done
  say "ws_kill: done (WITH SURVIVORS -- do not measure anything in this state)"
  exit 1
fi

say "ws_kill: done"
