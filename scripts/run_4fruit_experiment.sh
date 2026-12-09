#!/bin/bash
# Run 4-fruit pick-and-place experiment (ROS 2 Humble)

set -e

source /opt/ros/humble/setup.bash
source /workspace/install/setup.bash

export IGN_GAZEBO_RESOURCE_PATH=/workspace/src/sim/ua_ibvs_sim/models:${IGN_GAZEBO_RESOURCE_PATH}
export FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/fastdds.xml

echo "=== Starting 4-fruit pick-and-place experiment ==="
echo "Scene: bio (harvest_bench.world)"
echo "Arm: potato_arm"
echo "Method: hybrid"
echo "Max picks: 4"
echo "Placement objective: outer_surface"
echo "Singularity recovery: ENABLED"
echo "Verify distance: 0.05 m"
echo ""

# Kill any existing Gazebo
pkill -9 -x gzserver 2>/dev/null || true
pkill -9 -x gz 2>/dev/null || true
sleep 2

# Launch the experiment
ros2 launch potato_arm_bringup pick_place.launch.py \
    scene:=bio \
    world:=harvest_bench.world \
    arm:=potato_arm \
    method:=hybrid \
    harvest_all:=true \
    max_picks:=4 \
    crop:=harvest \
    reach_bias:=0.7 \
    placement_objective:=outer_surface \
    singularity_recovery_enabled:=true \
    singularity_recovery_gain:=0.5 \
    singularity_recovery_max_step:=0.02 \
    target_stationary_px_s:=2.0 \
    verify_distance_m:=0.05 \
    gui:=true \
    rviz:=true \
    2>&1 | tee /workspace/experiment_$(date +%Y%m%d_%H%M%S).log

echo "=== Experiment complete ==="