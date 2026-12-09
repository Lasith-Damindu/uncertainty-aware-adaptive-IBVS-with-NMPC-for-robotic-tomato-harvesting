"""Constant-velocity Kalman tracks over image blobs, with chi-square gating.

No ROS, so it can be exercised standalone.

WHY A FILTER AND NOT NEAREST-NEIGHBOUR
--------------------------------------
The old rule was "take the detection nearest the last centroid", with a fixed
120 px warning that never actually rejected anything. Two failures follow from
that. A single dropped frame leaves the target where it was while the arm keeps
moving, so the nearest blob next frame can be a DIFFERENT fruit - the servo
swaps target mid-approach and the swap is invisible. And a fixed radius is the
wrong shape of test: how far a blob may legitimately move in one frame depends
on how fast the arm was commanded to move and how long the frame took, both of
which are known.

A constant-velocity filter fixes both. It predicts where the fruit should be,
gates on the Mahalanobis distance of the innovation (2 DOF - only u,v gate -
at 99%, so a correct association is rejected 1% of the time), and can COAST on
the prediction for a few frames when a detection is missing instead of losing
the track. Track identity is preserved across all of that, so "which fruit am I
servoing to" is answerable from the log.

STATE
    x = [u, v, u_dot, v_dot, r]
u,v and their velocities are the constant-velocity part; r is a random walk,
because apparent radius grows with approach in a way that is not usefully
modelled as constant-rate over the handful of frames a track lives for.
"""
import numpy as np

# Chi-square 99th percentile, 2 degrees of freedom. Gating on (u,v) only.
CHI2_2DOF_99 = 9.21034


class Track(object):
    def __init__(self, tid, u, v, r, meas_px, meas_r_px, accel_px_s2):
        self.id = tid
        self.x = np.array([u, v, 0.0, 0.0, r], dtype=np.float64)
        # Position starts at measurement noise; velocity is unknown, so it
        # starts wide enough that the first update can set it from one frame.
        self.P = np.diag([meas_px ** 2, meas_px ** 2,
                          (8.0 * meas_px) ** 2, (8.0 * meas_px) ** 2,
                          meas_r_px ** 2]).astype(np.float64)
        self.meas_px = float(meas_px)
        self.meas_r_px = float(meas_r_px)
        self.q_a = float(accel_px_s2)
        self.misses = 0
        self.hits = 1
        self.age = 0

    # ---- prediction -----------------------------------------------------
    def predict(self, dt):
        F = np.eye(5)
        F[0, 2] = dt
        F[1, 3] = dt
        self.x = F @ self.x
        # Piecewise-white acceleration: the standard CV process noise. Written
        # out rather than tuned by hand so the one knob (q_a, px/s^2) has a
        # physical meaning - how hard the image feature can accelerate.
        s2 = self.q_a ** 2
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        Q = np.zeros((5, 5))
        for i, j in ((0, 2), (1, 3)):
            Q[i, i] = dt4 / 4.0 * s2
            Q[i, j] = Q[j, i] = dt3 / 2.0 * s2
            Q[j, j] = dt2 * s2
        # Radius random walk, scaled the same way so it stays dimensionally
        # sane as dt varies.
        Q[4, 4] = dt2 * (0.5 * self.q_a) ** 2
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    # ---- association ----------------------------------------------------
    def innovation(self, u, v):
        """(residual, S) in the (u,v) subspace the gate uses."""
        H = np.zeros((2, 5))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        R = np.diag([self.meas_px ** 2, self.meas_px ** 2])
        y = np.array([u - self.x[0], v - self.x[1]])
        S = H @ self.P @ H.T + R
        return y, S

    def mahalanobis2(self, u, v):
        y, S = self.innovation(u, v)
        try:
            return float(y @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            return float("inf")

    # ---- update ---------------------------------------------------------
    def update(self, u, v, r):
        H = np.zeros((3, 5))
        H[0, 0] = H[1, 1] = 1.0
        H[2, 4] = 1.0
        R = np.diag([self.meas_px ** 2, self.meas_px ** 2,
                     self.meas_r_px ** 2])
        z = np.array([u, v, r], dtype=np.float64)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(5) - K @ H
        # Joseph form: stays symmetric positive-definite under the repeated
        # coast-then-update cycle a dropped frame produces.
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.misses = 0
        self.hits += 1

    @property
    def uv(self):
        return float(self.x[0]), float(self.x[1])

    @property
    def r(self):
        return float(self.x[4])


class Tracker(object):
    """Multi-track manager. Greedy assignment, which is sufficient here: the
    fruit are far apart relative to their gates, so the assignment is almost
    always unambiguous and the Hungarian algorithm would buy nothing."""

    def __init__(self, meas_px=3.0, meas_r_px=2.0, accel_px_s2=400.0,
                 miss_tolerance=3):
        self.meas_px = meas_px
        self.meas_r_px = meas_r_px
        self.accel_px_s2 = accel_px_s2
        self.miss_tolerance = miss_tolerance
        self.tracks = []
        self._next_id = 0

    def configure(self, meas_px, meas_r_px, accel_px_s2, miss_tolerance):
        self.meas_px = meas_px
        self.meas_r_px = meas_r_px
        self.accel_px_s2 = accel_px_s2
        self.miss_tolerance = miss_tolerance

    def reset(self):
        self.tracks = []

    def step(self, dets, dt, d_max):
        """Advance one frame.

        dets: sequence of (u, v, r). d_max: Euclidean ceiling in px, applied on
        top of the chi-square gate so a diverged covariance cannot open the gate
        without limit.

        Returns (acquired_ids, lost_ids, assoc_failures) where assoc_failures
        is a list of (track_id, d_px, d_max, chi2) for tracks that had a nearest
        detection but could not accept it - the numbers the log line needs.
        """
        for t in self.tracks:
            t.predict(dt)

        unused = list(range(len(dets)))
        failures = []

        # Oldest, best-established tracks claim their detection first.
        for t in sorted(self.tracks, key=lambda k: (-k.hits, k.id)):
            best_i, best_d2, best_d = None, None, None
            for i in unused:
                u, v, _r = dets[i]
                d2 = t.mahalanobis2(u, v)
                if best_d2 is None or d2 < best_d2:
                    best_d2 = d2
                    best_i = i
                    best_d = float(np.hypot(u - t.x[0], v - t.x[1]))
            if best_i is None:
                t.misses += 1
                continue
            if best_d2 <= CHI2_2DOF_99 and best_d <= d_max:
                u, v, r = dets[best_i]
                t.update(u, v, r)
                unused.remove(best_i)
            else:
                t.misses += 1
                failures.append((t.id, best_d, d_max, best_d2))

        lost = [t.id for t in self.tracks if t.misses > self.miss_tolerance]
        self.tracks = [t for t in self.tracks
                       if t.misses <= self.miss_tolerance]

        acquired = []
        for i in unused:
            u, v, r = dets[i]
            t = Track(self._next_id, u, v, r, self.meas_px, self.meas_r_px,
                      self.accel_px_s2)
            self._next_id += 1
            self.tracks.append(t)
            acquired.append(t.id)

        return acquired, lost, failures

    def get(self, tid):
        for t in self.tracks:
            if t.id == tid:
                return t
        return None
