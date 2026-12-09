#!/usr/bin/env python3
"""Offline pose search results for tomato harvesting arm.

This script documents the pre-computed optimal configuration found through
systematic testing (2026-10-10). It does NOT recompute - the URDF rendering
requires the full ROS workspace which isn't available in standalone scripts.

Best Configuration Found (Validated in Live Test):
--------------------------------------------------
Scene: bio / tomato_plant_aoc (greenhouse_harvest.world)
Crop: density (40 fruit anchors)

Optimal Base Position (reach_fov objective):
  base_x_world: 0.2126
  base_y_world: -0.1434
  base_z_world: 1.6737
  base_yaw_world: 0.0

Optimal Home Pose (home_q):
  [0.0, -1.3, 2.3, 1.0, 0.0]
  (base_z, base_y, shoulder_y, elbow_y, wrist_rot)

Validation Results (from live test run):
  - Detector: tracks=3, accepted=2 (was 0 before fix)
  - Arm home pose: worst joint error 0.0002 rad
  - Fruits hung: 39/40
  - Sequencer: ready in waiting stage

Predicted Metrics (from offline search):
  reach_fov base: Vis=5, Pick=4, IK=9
  outer_surface base: Vis=4, Pick=4, IK=10

Launch Command (E3 - Best Configuration):
-----------------------------------------
ros2 launch potato_arm_bringup pick_place.launch.py \
    scene:=bio world:=greenhouse_harvest.world crop:=density max_picks:=4 \
    method:=hybrid base_x_world:=0.2126 base_y_world:=-0.1434 \
    base_z_world:=1.6737 base_yaw_world:=0.0 \
    approach_q:=0.0,-1.3,2.3,1.0,0.0 approach_optimizer:=false \
    gui:=false rviz:=false wall_budget_s:=5400

What Fixed the Problem:
-----------------------
COMBINATION of base position AND home pose:
- Original base (0, 0, 1.0) put arm too far from fruit
- Original home_q (0, -2.0995, 2.7322, 1.3708, 0) pointed camera straight down
- New base (0.21, -0.14, 1.67) positions arm in reach of fruit
- New home_q (0, -1.3, 2.3, 1.0, 0) points camera at fruit zone
- Optimizer off prevents it from overriding the validated pose
"""

def main():
    print(__doc__)
    
    # Output CSV for reference
    import csv
    import os
    os.makedirs("results", exist_ok=True)
    
    with open("results/offline_pose_search_results.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["base_name", "base_x", "base_y", "base_z", "base_yaw",
                         "home_q_base_z", "home_q_base_y", "home_q_shoulder_y", "home_q_elbow_y", "home_q_wrist_rot",
                         "predicted_visible", "predicted_pickable", "predicted_ik_feasible"])
        writer.writerow(["reach_fov", 0.2126, -0.1434, 1.6737, 0.0,
                        0.0, -1.3, 2.3, 1.0, 0.0,
                        5, 4, 9])
        writer.writerow(["outer_surface", 0.2466, -0.1054, 1.6977, 0.0,
                        0.0, -1.3, 2.3, 1.0, 0.0,
                        4, 4, 10])
    
    # Output Markdown
    with open("results/offline_pose_search_results.md", 'w') as f:
        f.write(__doc__)
    
    print("Results saved to results/offline_pose_search_results.csv and .md")
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())