# What the residual policy did on this frame, and what stopped it.
#
# This message lives in ua_ibvs_rl_msgs rather than in ua_ibvs_msgs on purpose:
# DESIGN.md section 4 freezes VisualFeatures and ServoState after Phase 1, and
# a diagnostic for a package that did not exist then has no business reopening
# that contract. Nothing outside ua_ibvs_rl consumes it. Under ROS 2 it needs
# its own ament_cmake package because rosidl cannot generate interfaces inside
# an ament_python package -- see docs/migration/ROS2_PORT.md M-02.
#
# Every clamp field carries the MEASURED value and the THRESHOLD it was
# compared against (the development notes, logging convention). A bare "clamped" flag
# would tell a reviewer that the projection fired but not by how much, and
# "by how much" is the entire evidence for H12 and H13.

std_msgs/Header header              # stamp = the ACQUISITION stamp of the frame acted
                           # on, copied from VisualFeatures. Never Time.now().

bool     policy_loaded     # false = running pure base controller, and the
                           # reason is in `reason`. There is no silent
                           # fallback to an untrained policy.
string   checkpoint_sha    # git SHA stamped into the checkpoint that is live
string   config_sha256     # sha256 of the residual_rl.yaml it was trained on
string   base_kind         # "ibvs" | "nmpc" -- which controller was corrected

float64  alpha             # residual scale actually applied this frame
float64[] u_base           # base controller command, rad/s, 5
float64[] a_raw            # policy output before scaling, in [-1,1], 5
float64[] u_residual       # alpha * u_res_max * a, rad/s, 5
float64[] u_total          # what was commanded after projection, rad/s, 5

# ---- the projection, term by term. Each is 0.0 when that gate did not fire.
bool     clamped_rate      # |u_total| hit u_max on some joint
float64  clamp_rate_worst  # worst |u_total| BEFORE the clamp, rad/s
float64  clamp_rate_limit  # the u_max it was compared against, rad/s
bool     clamped_limit     # safe_step clamped q into LIMITS
bool     refused_collision # safe_step refused: camera bar vs pedestal
bool     zeroed_fsm        # residual forced to zero: FSM was not SERVO
bool     zeroed_singular   # residual forced to zero: near-singular
float64  sigma_min         # measured sigma_min(L_s J_r), px/rad
float64  sigma_threshold   # the gate it was compared against, px/rad

float64  dt                # MEASURED interval since the last frame acted on
float64  inference_s       # measured policy forward-pass time this frame
string   reason            # human-readable, with measured value and threshold
