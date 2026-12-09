# Telemetry from the ESP32's GET /status, republished as a ROS message by
# potato_arm_control/esp32_bridge_node.py -- the ROS equivalent of
# arm_monitor.py's live dashboard. See pick_and_place_server.ino and
# POTATO_ARM_OPERATING_GUIDE.md Stage 5.5 for what each field means.

std_msgs/Header header

bool reachable          # false if the last HTTP call to the ESP32 failed
bool estopped            # /stop latched; /pickandplace refused with 409
bool pca9685_ok

string[] joint_names
bool[] wired             # per-joint: physically wired and verified
float32[] requested_tick # what the host asked for
float32[] written_tick   # what the firmware actually wrote (post-clamp)
bool[] clamped           # requested != written this poll

float32 gripper_requested_tick
float32 gripper_written_tick
# NOT a wiring confirmation -- mirrors the firmware's g_gripperEverSet: true
# only once a grasp=true/false has been sent at least once since the ESP32
# last booted. Always false on a fresh boot before the first gripper
# command, regardless of whether the gripper is actually wired.
bool gripper_wired

int32 rssi
uint32 commands_served
uint32 clamp_events_total
