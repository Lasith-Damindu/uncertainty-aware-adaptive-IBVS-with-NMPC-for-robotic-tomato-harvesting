"""Constant-velocity Kalman tracks over image blobs, with confidence-scaled R.

No ROS, no CUDA, no camera -- import this on a laptop and the tests run.

PORTED from potato_arm_sim/src/potato_arm_sim/blob_track.py, which is live and
unchanged. The port exists because docs/ua_ibvs/DESIGN.md freezes the
ua_ibvs_* stack behind one message contract and forbids cross-package imports;
the original stays as a numerical cross-check oracle (see test_track.py).

WHAT IS CARRIED OVER UNCHANGED
------------------------------
A constant-velocity filter predicts where the fruit should be, gates on the
Mahalanobis distance of the innovation (2 DOF, 99%, so a correct association is
rejected 1% of the time), and COASTS on the prediction for a few frames when a
detection is missing instead of losing the track. Track identity survives all
of that, so "which fruit am I servoing to" is answerable from the log.

The Euclidean d_max ceiling is applied ON TOP of the chi-square gate, so a
covariance that has grown during a long coast cannot open the gate without
limit. That guard is load-bearing and must survive any future change here.

STATE
    x = [u, v, u_dot, v_dot, r]
u,v and their velocities are the constant-velocity part; r is a random walk,
because apparent radius grows with approach in a way that is not usefully
modelled as constant-rate over the handful of frames a track lives for.

WHAT IS NEW HERE, AND WHY
-------------------------
1. CONFIDENCE-SCALED MEASUREMENT NOISE.  R is divided by the per-detection
   confidence c:

       R(c) = diag(meas_px^2, meas_px^2, meas_r_px^2) / max(c, c_min)

   This is the whole reason the port exists. Sigma_s is then simply the
   posterior covariance in the measured subspace -- no ad-hoc post-hoc
   inflation factor bolted on afterwards. A low-confidence measurement is a
   noisy measurement, the filter already knows exactly what to do with that,
   and the covariance it returns is a real posterior rather than a heuristic.
   c_min bounds the inflation so a confidence of zero cannot produce a
   singular update.

2. The innovation and its chi-square are RETURNED, not just used for gating.
   They are the temporal-residual term of the confidence vector
   (docs/ua_ibvs/DESIGN.md section 4, c_temporal), and recomputing them
   downstream would mean two implementations that can disagree.

3. Optional HUNGARIAN assignment (scipy.optimize.linear_sum_assignment) behind
   a flag. Greedy stays the default -- the fruit are far apart relative to
   their gates, so the assignment is almost always unambiguous -- but the
   ablation has to be able to measure whether that is true. See
   docs/ua_ibvs/DESIGN_DECISIONS.md D-13.
"""
import numpy as np

# Chi-square 99th percentile, 2 degrees of freedom. Gating on (u,v) only.
CHI2_2DOF_99 = 9.21034


class Track(object):
    def __init__(self, tid, u, v, r, meas_px, meas_r_px, accel_px_s2, c_min):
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
        self.c_min = float(c_min)
        self.misses = 0
        self.hits = 1
        self.age = 0
        # Last accepted association, for the c_temporal term. None until the
        # track has been updated at least once after creation.
        self.last_chi2 = None
        # readiness T3.4: the innovation chi-square of THIS frame's measurement
        # for this track (Tracker.step sets it every frame): NaN when the
        # track coasted; for a track started from a measurement an existing
        # track REJECTED, that rejection's chi-square. last_chi2 (above)
        # keeps its meaning for the confidence terms.
        self.frame_chi2 = float("nan")

    # ---- prediction -----------------------------------------------------
    def predict(self, dt):
        F = np.eye(5)
        F[0, 2] = dt
        F[1, 3] = dt
        self.x = F @ self.x
        # Piecewise-white acceleration: the standard CV process noise. Written
        # out rather than tuned by hand so the one knob (q_a, px/s^2) has a
        # physical meaning -- how hard the image feature can accelerate.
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
    def _R(self, c):
        """Measurement noise, inflated by 1/c. See the module header.

        c is clamped at c_min rather than at 0: a detection with zero reported
        confidence is a very noisy measurement, not an infinitely noisy one,
        and letting R diverge makes the Kalman gain exactly zero, which would
        silently freeze the track while it still reported a hit.
        """
        inv = 1.0 / max(float(c), self.c_min)
        return np.diag([self.meas_px ** 2 * inv,
                        self.meas_px ** 2 * inv,
                        self.meas_r_px ** 2 * inv])

    def innovation(self, u, v, c=1.0):
        """(residual, S) in the (u,v) subspace the gate uses."""
        H = np.zeros((2, 5))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        R = self._R(c)[:2, :2]
        y = np.array([u - self.x[0], v - self.x[1]])
        S = H @ self.P @ H.T + R
        return y, S

    def mahalanobis2(self, u, v, c=1.0):
        y, S = self.innovation(u, v, c)
        try:
            return float(y @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            return float("inf")

    # ---- update ---------------------------------------------------------
    def update(self, u, v, r, c=1.0, chi2=None):
        H = np.zeros((3, 5))
        H[0, 0] = H[1, 1] = 1.0
        H[2, 4] = 1.0
        R = self._R(c)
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
        self.last_chi2 = chi2

    @property
    def uv(self):
        return float(self.x[0]), float(self.x[1])

    @property
    def r(self):
        return float(self.x[4])

    def sigma_s(self):
        """3x3 covariance of the MEASURED feature vector s = [u, v, r], px^2.

        This is the posterior covariance restricted to the observed subspace --
        rows/cols (0, 1, 4) of P, dropping the two velocity states, which are
        not features. It is what goes into VisualFeatures.sigma_s, and from
        there into the NMPC stage weight Q_k = diag(sigma_s)^-1.

        Symmetrised on the way out. P stays symmetric under the Joseph form,
        but only to floating-point round-off, and a consumer that Cholesky-
        factorises it deserves an exactly symmetric matrix.
        """
        idx = np.array([0, 1, 4])
        S = self.P[np.ix_(idx, idx)]
        return 0.5 * (S + S.T)


class Tracker(object):
    """Multi-track manager.

    Greedy assignment by default, ordered so the oldest, best-established
    tracks claim their detection first. Hungarian available behind a flag for
    the ablation -- see the module header.
    """

    def __init__(self, meas_px=3.0, meas_r_px=2.0, accel_px_s2=400.0,
                 miss_tolerance=3, c_min=0.05, assignment="greedy"):
        self.meas_px = meas_px
        self.meas_r_px = meas_r_px
        self.accel_px_s2 = accel_px_s2
        self.miss_tolerance = miss_tolerance
        self.c_min = c_min
        self.assignment = assignment
        self.tracks = []
        self._next_id = 0

    def configure(self, meas_px, meas_r_px, accel_px_s2, miss_tolerance,
                  c_min=None, assignment=None):
        self.meas_px = meas_px
        self.meas_r_px = meas_r_px
        self.accel_px_s2 = accel_px_s2
        self.miss_tolerance = miss_tolerance
        if c_min is not None:
            self.c_min = c_min
        if assignment is not None:
            self.assignment = assignment

    def reset(self):
        self.tracks = []

    # ---- assignment strategies ------------------------------------------
    def _pairs_greedy(self, dets, confs, d_max):
        """Yield (track, det_index, chi2, d_px) in claim order.

        Returns a list of candidate best matches, one per track, computed
        against the pool of detections not yet claimed by an older track.

        A detection is RESERVED only if the pair would actually pass the gate.
        A track whose best candidate fails the gate leaves that detection in
        the pool, so a younger track may still claim it and, failing that, it
        seeds a new track. Reserving on a failed match instead would let one
        bad track starve every other one of a perfectly good detection -- and
        it would silently diverge from potato_arm_sim.blob_track, which
        test_track.py pins this implementation against.
        """
        unused = list(range(len(dets)))
        out = []
        for t in sorted(self.tracks, key=lambda k: (-k.hits, k.id)):
            best = None
            for i in unused:
                u, v, _r = dets[i]
                d2 = t.mahalanobis2(u, v, confs[i])
                if best is None or d2 < best[1]:
                    best = (i, d2, float(np.hypot(u - t.x[0], v - t.x[1])))
            if best is None:
                out.append((t, None, None, None))
                continue
            out.append((t, best[0], best[1], best[2]))
            if best[1] <= CHI2_2DOF_99 and best[2] <= d_max:
                unused.remove(best[0])
        return out

    def _pairs_hungarian(self, dets, confs, d_max):
        """Globally optimal assignment on the Mahalanobis cost matrix.

        Falls back to greedy if scipy is unavailable, and SAYS SO by returning
        the fallback flag, so the caller can log which one actually ran rather
        than assuming the configured one did.
        """
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            return self._pairs_greedy(dets, confs, d_max), True
        if not self.tracks or not dets:
            return self._pairs_greedy(dets, confs, d_max), False

        ts = sorted(self.tracks, key=lambda k: (-k.hits, k.id))
        cost = np.zeros((len(ts), len(dets)))
        for a, t in enumerate(ts):
            for i, (u, v, _r) in enumerate(dets):
                cost[a, i] = t.mahalanobis2(u, v, confs[i])
        # A pair that could never pass the gate is made unattractive rather
        # than forbidden: the assignment must stay feasible, and the gate below
        # rejects it anyway. Using inf here would make the LAP unsolvable.
        cost = np.minimum(cost, 1e6)
        rows, cols = linear_sum_assignment(cost)

        assigned = {int(r): int(c) for r, c in zip(rows, cols)}
        out = []
        for a, t in enumerate(ts):
            i = assigned.get(a)
            if i is None:
                out.append((t, None, None, None))
                continue
            u, v, _r = dets[i]
            out.append((t, i, float(cost[a, i]),
                        float(np.hypot(u - t.x[0], v - t.x[1]))))
        return out, False

    # ---- one frame -------------------------------------------------------
    def step(self, dets, dt, d_max, confs=None):
        """Advance one frame.

        dets: sequence of (u, v, r). confs: per-detection confidence in [0,1],
        defaulting to 1.0. d_max: Euclidean ceiling in px, applied ON TOP of
        the chi-square gate so a diverged covariance cannot open the gate
        without limit.

        Returns (acquired_ids, lost_ids, failures, used_fallback) where
        failures is a list of (track_id, d_px, d_max, chi2) for tracks that had
        a nearest detection but could not accept it -- the numbers the log line
        needs. Never a bare verdict.
        """
        if confs is None:
            confs = [1.0] * len(dets)

        for t in self.tracks:
            t.predict(dt)

        used_fallback = False
        if self.assignment == "hungarian":
            pairs, used_fallback = self._pairs_hungarian(dets, confs, d_max)
        else:
            pairs = self._pairs_greedy(dets, confs, d_max)

        failures = []
        claimed = set()
        rejected = {}           # detection index -> smallest chi2 that refused it
        for t in self.tracks:
            t.frame_chi2 = float("nan")
        for t, i, chi2, d_px in pairs:
            if i is None:
                t.misses += 1
                continue
            if chi2 <= CHI2_2DOF_99 and d_px <= d_max:
                u, v, r = dets[i]
                t.update(u, v, r, confs[i], chi2)
                t.frame_chi2 = float(chi2)
                claimed.add(i)
            else:
                t.misses += 1
                failures.append((t.id, d_px, d_max, chi2))
                # beyond d_max it is another object, not an inconsistent
                # measurement of this one, so only chi2 refusals inside d_max
                if d_px <= d_max:
                    rejected[i] = min(float(chi2), rejected.get(i, float("inf")))

        lost = [t.id for t in self.tracks if t.misses > self.miss_tolerance]
        self.tracks = [t for t in self.tracks
                       if t.misses <= self.miss_tolerance]

        acquired = []
        for i in range(len(dets)):
            if i in claimed:
                continue
            u, v, r = dets[i]
            t = Track(self._next_id, u, v, r, self.meas_px, self.meas_r_px,
                      self.accel_px_s2, self.c_min)
            t.frame_chi2 = rejected.get(i, float("nan"))
            self._next_id += 1
            self.tracks.append(t)
            acquired.append(t.id)

        return acquired, lost, failures, used_fallback

    def get(self, tid):
        for t in self.tracks:
            if t.id == tid:
                return t
        return None
