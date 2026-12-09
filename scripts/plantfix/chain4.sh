#!/bin/bash
# Quasi-static bend decision (user, 2026-10-28, A+B checkpoint item 4): keep
# the 20 ms filter; bend light fruit quasi-statically so the test measures the
# threshold, not a dynamic flip. settle_check.py qs: each +0.5 % increment
# only once the fruit and its knuckle are still. The seven bend plants of
# chain3 (13 bends), severed test fruit removed; all within +-5 %?
# One simulator at a time. Budget (RTF ~0.05): ~4-5 h.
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
for d in $G/cherry_0[012]; do
  run v5_$(basename $d) $d/model $d/anchors.yaml 20 bend_limit_source:=anchors_meta bend=$(bend_stages $d) ff.remove_detached_fruit:=true qs
done
run v5_base $P/models/tomato_plant_aoc $P/config/fruit_anchors_aoc.yaml 20 bend=auto ff.remove_detached_fruit:=true qs
for d in $G/truss_tov_0[012]; do
  run v5_$(basename $d) $d/model $d/anchors.yaml 20 bend_limit_source:=anchors_meta bend=$(bend_stages $d) ff.remove_detached_fruit:=true qs
done
echo "$(date +%H:%M) chain4 done"
