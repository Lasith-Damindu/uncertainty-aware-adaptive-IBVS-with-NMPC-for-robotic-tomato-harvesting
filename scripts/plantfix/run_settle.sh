#!/bin/bash
# run_settle.sh NAME MODEL_DIR ANCHORS [settle_check args...]
# One settle/bend run. Refuses to start beside any other simulator; its own
# gz partition per run; timeout sends SIGINT so settle_check's cleanup (which
# kills every process it started) always runs.
# DOMAIN (default 92) and MAXSIMS (default 1, refuse if any other plantfix
# simulator runs) let chain2.sh run two at once (user decision 2026-10-28).
S=${PLANTFIX_RESULTS:-/home/jetson/ros2_ws/results/fruit_v6/plantfix}   # results root (outside git)
D=$(dirname "$(readlink -f "$0")")                                    # these scripts
name=$1; shift
part=settle_${name}_$(date +%H%M%S)
docker exec ros2_humble bash -c "n=\$(ps -eo stat,cmd | grep -E '[i]gn gazebo' | grep -vc '^Z'); mine=\$(ps -eo stat,cmd | grep -E '[i]gn gazebo.*$S' | grep -vc '^Z'); echo other_sims=\$n own_sims=\$mine; [ \$mine -lt ${MAXSIMS:-1} ] || { echo REFUSED; exit 3; }; [ \$n = 0 ] || echo 'RUN BESIDE OTHER SIMULATOR(S) (user decision: run alongside pick_place)'; source /home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/setup_env.sh >/dev/null 2>&1; export ROS_DOMAIN_ID=${DOMAIN:-92} IGN_PARTITION=$part GZ_PARTITION=$part; cd /; timeout -s INT 5000 python3 $D/settle_check.py $S/$name $*" > $S/$name.out 2>&1
echo "$(date +%H:%M) $name done (rc $?)"
