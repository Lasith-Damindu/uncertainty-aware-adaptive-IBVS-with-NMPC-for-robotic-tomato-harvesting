#!/bin/bash
# Step 1 phase 1 validation (user decisions 2026-10-28): the new behaviour
# throughout -- in-simulation break check (break_eval sim), pedicel dampers
# derived per fruit, no fruit shells (gen_v3 plants, committed plant ab89a85)
# -- then pick_place with the search gate and the ego-motion tracker.
# TWO simulators at a time (user decision 1), each its own ROS_DOMAIN_ID (92,
# 94) and gz partition. A bench fault or timeout in either (invalid run, dead
# process, timeout, refusal, no settle.json) switches the rest to ONE at a
# time and reruns the faulted plant(s) that way. Bend plants first.
S=${PLANTFIX_RESULTS:-/home/jetson/ros2_ws/results/fruit_v6/plantfix}   # results root (outside git)
D=$(dirname "$(readlink -f "$0")")                                    # these scripts
P=/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/src/sim/ua_ibvs_sim
G=$S/gen_v3
LOG=$S/chain2.load.log
( while true; do echo "$(date +%H:%M:%S) $(cut -d' ' -f1-3 /proc/loadavg) sims=$(docker exec ros2_humble bash -c "ps -eo stat,cmd | grep -E '[i]gn gazebo' | grep -vc '^Z'")" >> $LOG; sleep 60; done ) &
MON=$!
trap "kill $MON 2>/dev/null" EXIT
free_all() { [ "$(docker exec ros2_humble bash -c "ps -eo stat,cmd | grep -E '[i]gn gazebo' | grep -vc '^Z'")" = 0 ]; }
bend_stages() { python3 -c "
st = ['green', 'breaker', 'turning', 'pink', 'light_red', 'red']
import yaml
a = [e for e in yaml.safe_load(open('$1/anchors.yaml'))['fruit_anchors'] if '_t' in e['id']]
a.sort(key=lambda e: (st.index(e['ripeness']), e['name']))
print('auto:%s,%s' % (a[0]['ripeness'], a[-1]['ripeness']))"; }
# job = "NAME MODEL ANCHORS ARGS..."
jobs=("base_v3 $P/models/tomato_plant_aoc $P/config/fruit_anchors_aoc.yaml 20 bend=auto")
for d in $G/cherry_0[012] $G/truss_tov_0[012]; do
  jobs+=("v3_$(basename $d) $d/model $d/anchors.yaml 20 bend_limit_source:=anchors_meta bend=$(bend_stages $d)")
done
for d in $G/cherry_0[3-9] $G/truss_tov_0[3-9]; do
  jobs+=("v3_$(basename $d) $d/model $d/anchors.yaml 20 bend_limit_source:=anchors_meta")
done
fault() {  # prints why run $1 is a bench fault, nothing if it is clean
  python3 - "$S/$1" "$S/$1.out" <<'PY'
import json, os, sys
d, out = sys.argv[1], sys.argv[2]
o = open(out).read() if os.path.exists(out) else ""
if "REFUSED" in o: print("refused"); sys.exit()
f = os.path.join(d, "settle.json")
if not os.path.exists(f): print("no settle.json (timeout or crash)"); sys.exit()
j = json.load(open(f))
if not j.get("valid"): print("invalid: %s" % j.get("invalid_reason")); sys.exit()
if j.get("static_timeout"): print("static_timeout")
PY
}
run() {  # run JOB on DOMAIN with MAXSIMS
  set -- $1 "$2" "$3"
  local job=("$@"); local dom=${job[-2]} max=${job[-1]}; unset 'job[-1]' 'job[-1]'
  DOMAIN=$dom MAXSIMS=$max $D/run_settle.sh "${job[@]}"
}
mode=parallel; i=0; n=${#jobs[@]}; redo=()
until free_all; do sleep 60; done
while [ $i -lt $n ]; do
  if [ $mode = parallel ] && [ $((i + 1)) -lt $n ]; then
    a=${jobs[$i]}; b=${jobs[$((i + 1))]}
    run "$a" 92 2 & pa=$!; sleep 90; run "$b" 94 2 & pb=$!; wait $pa $pb
    for j in "$a" "$b"; do
      w=$(fault ${j%% *})
      if [ -n "$w" ]; then
        echo "$(date +%H:%M) FAULT ${j%% *}: $w -- switching to one at a time"
        mode=sequential; mkdir -p $S/superseded_parallel_fault; mv $S/${j%% *} $S/${j%% *}.out $S/superseded_parallel_fault/ 2>/dev/null
        redo+=("$j")
      fi
    done
    i=$((i + 2))
    if [ $i = 2 ]; then  # gate: the committed plant's bend must break WITH the plugin's record
      python3 - <<'PY' || { echo "$(date +%H:%M) GATE FAILED: base_v3 bend has no plugin break record, chain stopped"; exit 1; }
import json, sys
d = json.load(open("/home/jetson/ros2_ws/results/fruit_v6/plantfix/base_v3/settle.json"))
b = next((x for x in d.get("bend") or [] if not x.get("untestable")), {})
k = b.get("knuckle") or {}
print("gate:", d.get("valid"), b.get("broke"), k.get("plugin"))
sys.exit(0 if d.get("valid") and b.get("broke") and (k.get("plugin") or {}).get("delay_s") else 1)
PY
    fi
  else
    until free_all; do sleep 60; done
    run "${jobs[$i]}" 92 1; w=$(fault ${jobs[$i]%% *}); [ -n "$w" ] && echo "$(date +%H:%M) FAULT ${jobs[$i]%% *} (sequential): $w"
    i=$((i + 1))
  fi
done
for j in "${redo[@]}"; do
  until free_all; do sleep 60; done
  run "$j" 92 1; w=$(fault ${j%% *}); echo "$(date +%H:%M) rerun ${j%% *} sequential: ${w:-clean}"
done
until free_all; do sleep 60; done; $D/pick_place_check.sh after3 new
echo "$(date +%H:%M) chain2 done (mode at end: $mode)"
