# The ONLY interface between ua_ibvs_perception and ua_ibvs_control.
#
# Frozen after Phase 1. No shared globals, no direct imports across the
# packages -- this message is the whole contract. That is what makes the
# ablations and any future compute split possible.
#
# It deliberately does NOT extend potato_arm_msgs/PotatoDetection: that message
# is on the live hardware grasp path and must not move under it.
#
# See docs/ua_ibvs/DESIGN.md section 4 for the contract, and D-09 / D-12 in
# DESIGN_DECISIONS.md for why feature_kind defaults to "uvr" and why
# c_heatmap is allowed to be NaN.

# stamp = the ACQUISITION stamp of the frame these features came from, copied
# from the image header. NEVER rospy.Time.now(): a controller that acts once
# per new frame gates on this stamp, and a free-running clock would make every
# frame look new. See DESIGN.md section 6.1 for the run this cost.
std_msgs/Header header

# Optical frame the features live in. REP-103: z forward, x right, y down.
string frame_id

# Persistent across frames AND across misses. A per-frame contour index is not
# an ID -- re-picking the largest blob every tick makes the controller swap
# targets mid-approach, which looks like an oscillating servo but is really an
# association bug.
uint32 track_id

# ---------------------------------------------------------------------------
# THE FEATURE VECTOR
# ---------------------------------------------------------------------------
# Layout is named by feature_kind, so a consumer never has to guess:
#   "uvr"       n_f = 3, s = [u, v, r]      centroid px, centroid px, radius px
#   "keypoints" n_f = 2N, s = [u1,v1,...]
#
# "uvr" is the default and the one every Phase 2-6 result is reported against.
# The radius feature is not a convenience: it is what lets IBVS servo BELOW the
# 0.20 m stereo depth floor via Z = fx*R/r, and the camera ends up ~0.155 m from
# the fruit at grasp. See DESIGN_DECISIONS.md D-09.
string feature_kind
float64[] s

# Row-major n_f x n_f covariance, px^2. This is the single quantity the whole
# architecture is built around: it drives the servo gain, the NMPC stage weight
# Q_k = diag(sigma_s)^-1, and the inflation during occluded propagation.
float64[] sigma_s

# ---------------------------------------------------------------------------
# RANGE
# ---------------------------------------------------------------------------
float64 z                  # metres
float64 sigma_z            # metres, 1 sigma

uint8 Z_UNKNOWN = 0
uint8 Z_STEREO  = 1        # from the depth image
uint8 Z_RADIUS  = 2        # from Z = fx*R/r_px, the a-priori fruit size
uint8 Z_FUSED   = 3        # inverse-variance blend of the two
uint8 z_source

# ---------------------------------------------------------------------------
# CONFIDENCE
# ---------------------------------------------------------------------------
# Aggregate c in [0,1], and its four components published SEPARATELY so an
# ablation can re-weight them offline without re-running anything.
float64 confidence
float64 c_detector
float64 c_heatmap          # NaN when no keypoint model is loaded.
                           # NaN means NOT MEASURED and is never silently
                           # replaced by a neutral value -- that is the
                           # no-silent-fallback rule, at the message level.
float64 c_depth
float64 c_temporal

# ---------------------------------------------------------------------------
# PROVENANCE OF THIS SAMPLE
# ---------------------------------------------------------------------------
bool predicted             # true = propagated by the filter, not measured
uint32 n_missed            # consecutive frames coasted
