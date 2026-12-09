#!/bin/bash
# Step 1 phase 1: the 10 + 10 validation plants, same cultivars, seeds and
# single-fruit count as gen/, from the MAIN checkout with the step 1 plant
# fixes (no fruit shells ab89a85, derived pedicel damping a66db91). Each
# log must show FRUIT-BODY PASS (the build fails otherwise).
S=${PLANTFIX_RESULTS:-/home/jetson/ros2_ws/results/fruit_v6/plantfix}   # results root (outside git)
D=$(dirname "$(readlink -f "$0")")                                    # these scripts
P=/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/src/sim/ua_ibvs_sim
for cv in cherry truss_tov; do for seed in $(seq 0 9); do
  d=$S/gen_v3/${cv}_$(printf %02d $seed); [ -f $d/anchors.yaml ] && grep -q "^meta" $d/anchors.yaml && continue
  docker exec ros2_humble bash -c "source /home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/setup_env.sh >/dev/null 2>&1; cd $P && timeout 900 python3 scripts/make_aoc_plant.py --num-single-fruit 28 --cultivar $cv --single-fruit-seed $seed --out-model $d/model --out-anchors $d/anchors.yaml" > $d.gen.log 2>&1
  echo "$cv $seed rc=$? $(grep -E '^FRUIT-BODY' $d.gen.log | cut -c1-60) | $(grep -E '^SHELLS' $d.gen.log | cut -c10-40)"
done; done
