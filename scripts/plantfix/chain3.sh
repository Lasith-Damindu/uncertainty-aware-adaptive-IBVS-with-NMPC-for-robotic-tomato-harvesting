#!/bin/bash
# Knock-on decision (user, 2026-10-28): bend moment averaged over 20 ms in the
# plugin (fruit_physics.yaml bend_filter_s), release still 3 steps after the
# FILTERED limit. One simulator at a time.
# 1. truss_tov_01 as before (fruit_16 then fruit_02), no removal, every
#    knuckle logged: knock-on breaks after the filter (before: 2, both v3 runs).
# 2. The seven bend plants, the severed test fruit removed (bench only):
#    filtered and raw knuckle moment at the break, +-5 %.
S=${PLANTFIX_RESULTS:-/home/jetson/ros2_ws/results/fruit_v6/plantfix}   # results root (outside git)
D=$(dirname "$(readlink -f "$0")")                                    # these scripts
P=/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/src/sim/ua_ibvs_sim
G=$S/gen_v3
free_all() { [ "$(docker exec ros2_humble bash -c "ps -eo stat,cmd | grep -E '[i]gn gazebo' | grep -vc '^Z'")" = 0 ]; }
bend_stages() { python3 -c "
st = ['green', 'breaker', 'turning', 'pink', 'light_red', 'red']
import yaml
a = [e for e in yaml.safe_load(open('$1/anchors.yaml'))['fruit_anchors'] if '_t' in e['id']]
a.sort(key=lambda e: (st.index(e['ripeness']), e['name']))
print('auto:%s,%s' % (a[0]['ripeness'], a[-1]['ripeness']))"; }
run() { until free_all; do sleep 60; done; DOMAIN=92 MAXSIMS=1 $D/run_settle.sh "$@"; }
d=$G/truss_tov_01
run v4_knock_truss_tov_01 $d/model $d/anchors.yaml 20 bend_limit_source:=anchors_meta bend=$(bend_stages $d) logall
run v4_base $P/models/tomato_plant_aoc $P/config/fruit_anchors_aoc.yaml 20 bend=auto ff.remove_detached_fruit:=true
for d in $G/cherry_0[012] $G/truss_tov_0[012]; do
  run v4_$(basename $d) $d/model $d/anchors.yaml 20 bend_limit_source:=anchors_meta bend=$(bend_stages $d) ff.remove_detached_fruit:=true
done
echo "$(date +%H:%M) chain3 done"
