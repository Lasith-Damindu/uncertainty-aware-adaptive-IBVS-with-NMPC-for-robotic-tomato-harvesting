"""Run the ROS-free policy/planner tests directly from a source checkout."""
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[3]
for package in ("control/visual_servo_control", "common/visual_servo_core",
                "common/potato_arm_kinematics", "sim/ua_ibvs_sim"):
    sys.path.insert(0, str(SRC / package))
