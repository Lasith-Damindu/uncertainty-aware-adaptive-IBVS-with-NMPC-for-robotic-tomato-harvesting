# The uncertainty node's scheduled gain for ONE track on ONE frame
# (readiness T3.4, report H3). A diagnostic/control side channel: the frozen
# VisualFeatures contract is unchanged. The servo matches it to its own frame
# by header.stamp (the detection's ACQUISITION stamp, copied through) and to
# its target by the nearest (u, v).
std_msgs/Header header
uint32 track_id
float64 u                  # px, the track's feature this frame
float64 v                  # px
float64 lambda_unc         # report (10): the scheduled gain, in [lambda_min, lambda_max]
float64 lambda_min
float64 lambda_max
float64 chi2               # the track's innovation chi-square this frame (9); NaN if none
float64 confidence         # aggregate confidence c, NaN if nothing measured
bool predicted             # true = coasted, no measurement this frame
