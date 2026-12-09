# Array of fruit tracks for the world model.
#
# Published by the perception stack after fusing detections across scans.
# The world model node maintains this and the planner consumes it.
std_msgs/Header header

Fruit[] fruits

# World model metadata
uint32 n_tracks_total
uint32 n_fruits_visible
uint32 n_fruits_occluded
float64 oldest_track_age_s
float64 newest_track_age_s