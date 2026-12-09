"""Target-motion feed-forward for the image-based laws (readiness T3.2, report H2).

THE LAG. The proportional law (12) drives e to zero only for a still target. A
fruit drifting at constant image speed s_dot_t leaves e = -s_dot_t/lambda in
steady state (report (18)): the law needs an error to produce the velocity
that keeps up.

THE TERM, report equation (20). With e = s - s* and the camera moving at
J q_dot, the error changes as e_dot = Js q_dot + s_dot_t. Asking for
e_dot = -lambda e gives

    q_dot = Js^+ (-lambda e - s_dot_t)                               (20)

s_dot_t is not measured. The tracker's velocity s_dot_KF is the TOTAL image
motion, the target's own plus what the camera's motion caused; the second part
is Js q_dot_prev, the joint rate applied at the previous frame. So

    s_dot_t = s_dot_KF - Js q_dot_prev

SUBTRACTED BEFORE THE FILTER, NOT AFTER IT. Taken literally, (20) subtracts
the last command's image motion from the FILTERED velocity. The filter lags
(it blends several frames), the subtraction does not, and the difference is
the command's own recent change, fed straight back into the command. MEASURED
in test_feedforward.py's closed loop (lambda 1, 5 Hz, 10 px/s drift): the
literal form diverged to errors of 400 px. So TargetVelocity integrates the
camera-induced displacement sum(Js q_dot dt) and filters the measurement
MINUS it: the filter then sees only the target's own motion and its velocity
is s_dot_t directly. Same quantity as (20), with the subtraction where the
filter's lag cannot turn it into feedback.

Only (u, v) are fed forward. The report feeds the radius component forward
only while range is valid; this tracker models r as a random walk with no rate
(blob_track.py), so there is no s_dot_KF for it and that row stays zero. A
target closing along the optical axis is therefore not compensated.

eta, "the uncompensated fraction", needs the true target velocity, so it is
computed where that is known (the kinematic study); the node logs s_dot_t and
the command spread so both can be compared run to run.
"""
import numpy as np

from visual_servo_core.blob_track import Track


class TargetVelocity:
    """s_dot_t of Eq. (20) from a constant-velocity filter on camera-compensated
    image positions (u, v). One target; reset when it changes."""

    def __init__(self, meas_px, accel_px_s2):
        self.meas_px, self.accel = float(meas_px), float(accel_px_s2)
        self.reset()

    def reset(self):
        self.track = None
        self.offset = np.zeros(2)     # camera-induced image displacement, px

    def update(self, u, v, dt, cam_motion_px=None):
        """One frame. cam_motion_px: Js q_dot dt applied since the last frame.
        Returns (s_dot_t, hits)."""
        if cam_motion_px is not None:
            self.offset = self.offset + np.asarray(cam_motion_px, float)[:2]
        m = np.array([u, v], float) - self.offset
        if self.track is None:
            self.track = Track(0, m[0], m[1], 0.0, self.meas_px, 1.0, self.accel)
        else:
            self.track.predict(dt)
            self.track.update(m[0], m[1], 0.0)
        return self.track.x[2:4].copy(), self.track.hits


def target_image_velocity(s_dot_kf, Js, qdot_prev):
    """Implements the target term of Eq. (20) literally: s_dot_KF - Js q_dot_prev.

    Kept for reference and its test; the law uses TargetVelocity (see header)."""
    cam = np.asarray(Js, float) @ np.asarray(qdot_prev, float)
    return np.asarray(s_dot_kf, float)[:2] - cam[:2]


def feedforward_vector(s_dot_t, n_rows):
    """The task-space term added to lambda*e in Eq. (20): (u, v) then zeros."""
    out = np.zeros(int(n_rows))
    out[:2] = s_dot_t
    return out


class CommandSpread:
    """Per-approach standard deviation of the commanded joint rate (H2 metric)."""

    def __init__(self):
        self.rates = []

    def reset(self):
        self.rates = []

    def add(self, qdot):
        self.rates.append(np.asarray(qdot, float))

    def std(self):
        """Per-joint SD (rad/s), or None with fewer than two commands."""
        if len(self.rates) < 2:
            return None
        return np.std(np.vstack(self.rates), axis=0, ddof=1)
