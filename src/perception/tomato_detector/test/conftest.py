from pathlib import Path
import sys
SRC = Path(__file__).resolve().parents[3]
for package in ("perception/tomato_detector", "common/visual_servo_core",
                "control/visual_servo_control", "common/potato_arm_kinematics"):
    sys.path.insert(0, str(SRC / package))
