# World-model fruit track for multi-fruit harvesting.
#
# This extends VisualFeatures.msg with world-frame pose, ripeness, and occlusion.
# The track_id is persistent across scans and camera movements.
#
# See docs/ua_ibvs/DESIGN.md section 5 for the world-model contract.
std_msgs/Header header

# Persistent track ID across frames AND across scans.
# Must be stable for a given physical fruit.
uint32 track_id

# =====================================================================
# WORLD FRAME POSE (the primary addition over VisualFeatures)
# =====================================================================
# 3D pose of fruit centre in the world frame (frame_id = base_link or world).
# Includes full 6x6 covariance for fusion.
geometry_msgs/PoseWithCovariance pose

# Frame this pose is expressed in (typically "base_link" or "world")
string pose_frame_id

# =====================================================================
# IMAGE FEATURES (copied from VisualFeatures for completeness)
# =====================================================================
string feature_kind
float64[] s
float64[] sigma_s

# =====================================================================
# RANGE
# =====================================================================
float64 z
float64 sigma_z

uint8 Z_UNKNOWN = 0
uint8 Z_STEREO  = 1
uint8 Z_RADIUS  = 2
uint8 Z_FUSED   = 3
uint8 z_source

# =====================================================================
# CONFIDENCE
# =====================================================================
float64 confidence
float64 c_detector
float64 c_heatmap
float64 c_depth
float64 c_temporal

# =====================================================================
# PROVENANCE
# =====================================================================
bool predicted
uint32 n_missed

# =====================================================================
# FRUIT-SPECIFIC FIELDS (Phase 3 additions)
# =====================================================================
# Ripeness: "green", "breaker", "turning", "pink", "light_red", "red"
string ripeness

# Occlusion estimate [0,1]: fraction of fruit visible
# 0 = fully visible, 1 = fully occluded
float64 occlusion

# Confidence that this is a real fruit (not a false positive)
float64 fruit_confidence

# Number of times this track has been seen across all scans
uint32 n_observations

# Timestamp of last measurement (for staleness checking)
builtin_interfaces/Time last_seen