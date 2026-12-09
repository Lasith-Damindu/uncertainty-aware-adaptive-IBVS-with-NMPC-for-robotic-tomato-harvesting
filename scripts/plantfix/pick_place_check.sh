#!/bin/bash
# Step 1.3: quick pick_place regression check, abscission settle at the new
# default vs the old behaviour. Usage: pick_place_check.sh NAME old|new
# "old" flips the node's Step 1 defaults (settle_mode time, bend_reference
# zero) in the MAIN checkout for this run only and restores the file with git
# afterwards (pick_place's launch files are the user's and are not edited).
# Headless, default bio scene, max_picks 4, capped at 45 wall minutes.
S=${PLANTFIX_RESULTS:-/home/jetson/ros2_ws/results/fruit_v6/plantfix}   # results root (outside git)
D=$(dirname "$(readlink -f "$0")")                                    # these scripts
M=/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting
F=src/sim/ua_ibvs_sim/ua_ibvs_sim/abscission_node_enhanced.py
name=$1; mode=$2; out=$S/pp_$name; mkdir -p $out
n=$(docker exec ros2_humble bash -c "ps -eo stat,cmd | grep -E '[i]gn gazebo' | grep -vc '^Z'")
echo "other_sims=$n" > $out/run.log
[ "$n" != "0" ] && { echo "REFUSED: $n simulator(s) running" >> $out/run.log; exit 1; }
if [ "$mode" = old ]; then
  sed -i 's/self.declare_parameter("bend_reference", "rest")/self.declare_parameter("bend_reference", "zero")/; s/self.declare_parameter("settle_mode", "static")/self.declare_parameter("settle_mode", "time")/' $M/$F
  git -C $M diff --stat -- $F >> $out/run.log
fi
# part B (2026-10-28): what the fingers touch, at full rate, beside the run.
# LOGGER=0 none, LOGGER=noimg contacts and loads only (no camera subscription),
# default all; TIMEOUT wall s (default 2700) -- for diagnostics.
T=${TIMEOUT:-2700}
case ${LOGGER:-1} in
  0) echo "logger: off" >> $out/run.log ;;
  noimg) docker exec -d ros2_humble bash -c "source $M/setup_env.sh >/dev/null 2>&1; export ROS_DOMAIN_ID=93; cd /; timeout -s INT $((T + 60)) python3 $D/pp_contact_logger.py $out/contacts.jsonl --no-image > $out/contact_logger.log 2>&1" ;;
  *) docker exec -d ros2_humble bash -c "source $M/setup_env.sh >/dev/null 2>&1; export ROS_DOMAIN_ID=93; cd /; timeout -s INT $((T + 60)) python3 $D/pp_contact_logger.py $out/contacts.jsonl > $out/contact_logger.log 2>&1" ;;
esac
docker exec ros2_humble bash -c "source $M/setup_env.sh >/dev/null 2>&1; export ROS_DOMAIN_ID=93; cd /; timeout -s INT $T ros2 launch potato_arm_bringup pick_place.launch.py gui:=false rviz:=false max_picks:=4 out_dir:=$out" >> $out/run.log 2>&1
# leftovers of THIS run only: processes whose environment carries its domain
docker exec ros2_humble bash -c 'for p in $(ls /proc | grep -E "^[0-9]+$"); do tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qx ROS_DOMAIN_ID=93 && echo $p; done | xargs -r kill -9' >> $out/kill.log 2>&1
if [ "$mode" = old ]; then git -C $M checkout -- $F; git -C $M diff --quiet -- $F && echo "restored $F" >> $out/run.log; fi
echo "$(date +%H:%M) pp_$name done"
