# What the controller did this frame, and why.
#
# Every field that can trigger a refusal is published with the MEASURED value
# next to the THRESHOLD it was compared against, per the workspace logging
# convention. A bare verdict ("target lost") is not admissible here or in the
# logs.
#
# Published by ua_ibvs_control. Frozen after Phase 1 alongside VisualFeatures.

std_msgs/Header header

string fsm_state           # SEARCH | SERVO | PREDICT | RECOVER | HALT
string reason              # why this state, with the measured value AND the
                           # threshold, e.g.
                           # "assoc failed, d=143.8 > d_max=97.2 (dt=0.41)"

# ---- image error ----------------------------------------------------------
float64[] e                # feature error s - s*, px
float64 e_norm

# ---- gain -----------------------------------------------------------------
float64 lambda_nominal     # lambda(c) from the confidence schedule
float64 lambda_effective   # after the step-size cap
                           #   lam_eff = min(lambda, step_frac*r/(|e|*dt))
                           # which bounds commanded image motion to a fraction
                           # of the fruit's OWN apparent radius per frame, so
                           # the target cannot leave its neighbourhood at any
                           # range.

# ---- conditioning ---------------------------------------------------------
# sigma_min of L_s @ J_r, in PX PER RAD -- the gain of the worst-conditioned
# task direction. NOT sigma_min(J_r): different quantity, different units.
# Measured on this mount it runs 6.6 (home) to 9.3 (elbow back); the live gate
# is 2.0. Yoshikawa's w is ~1e6 here because L carries pixel units, which makes
# it useless as a fixed threshold. See DESIGN_DECISIONS.md D-07.
float64 sigma_min
float64 cond

# ---- adaptive interaction matrix ------------------------------------------
uint8 LHAT_ANALYTIC = 0
uint8 LHAT_BROYDEN  = 1
uint8 LHAT_CLAMPED  = 2
uint8 LHAT_RESET    = 3
uint8 l_hat_mode
float64 l_hat_drift        # ||L_hat - L_analytic||_F

# Rank of the span of recent camera-frame steps. v_c = J_r u with J_r 6x5, so
# this is at most 5 and fewer near a singular posture: AT MOST 5 OF L_hat's 6
# COLUMNS ARE EVER EXCITED. The rest are unobservable and drift on noise unless
# the clamp holds them. If adaptive L_hat shows no benefit, this is the first
# explanation to test. See DESIGN_DECISIONS.md D-08.
uint8 excitation_rank

# ---- NMPC -----------------------------------------------------------------
bool nmpc_active
float64 nmpc_solve_s       # measured, this solve
uint8 nmpc_status          # solver return code
bool nmpc_fell_back        # degraded to adaptive IBVS; logged with the
                           # measured solve time and the budget
float64 slack_fov          # 0 = FOV constraint inactive

# ---- timing ---------------------------------------------------------------
# MEASURED interval since the last frame the law acted on, clamped to
# [1/60, 0.5] s. Never 1/rate_hz. This loop has already been burned once by
# integrating stale data at 20 Hz against a 6 Hz camera.
float64 dt

# ---- output ---------------------------------------------------------------
float64[] u_cmd            # commanded joint velocity, rad/s, 5 joints:
                           # base_z, base_y, shoulder_y, elbow_y, wrist_rot
bool converged
