"""Per-track stabilisation of the blob accept/reject decision.

WHY THIS EXISTS
---------------
The detector's size gate was flapping: the SAME fruit alternated
ACCEPT / REJECT_SMALL between consecutive frames.

    blob id=3: n=0.41 ... r_meas=19.7 -> ACCEPT
    blob id=3: n=0.28 ... r_meas=14.6 -> REJECT_SMALL (n < 0.40)
    blob id=3: n=0.45 ... r_meas=19.6 -> ACCEPT

Two independent causes, and BOTH have to be fixed. Fixing either alone leaves
the other free to reproduce the symptom.

CAUSE 1 -- the operating point is wrong, so the decision sits on a cliff.
`n` is computed against a SCALAR belief about fruit size
(`fruit_diameter_m`, 0.040 m => R = 0.020 m), but the plantation scene's
18 fruit span R = 10.80 .. 22.97 mm, a 2.13x spread (measured from
models/tomato_plant_bio/model.sdf). For a fruit whose true radius is 11.3 mm
the BEST ATTAINABLE n -- perfect mask, perfect depth, zero noise -- is

    n_best = (R_true / R_belief)^2 = (0.0113 / 0.0200)^2 = 0.319

against a gate of 0.40. Three of the eighteen fruit are therefore rejected
BY CONSTRUCTION. The observed blob sits at n ~ 0.35 not because the mask is
bad but because the prior is wrong, and once the operating point is parked on
the threshold any noise at all flips the verdict.

The fix for cause 1 is GATE_RADIUS: test the MEASURED physical radius
R_obs = r_meas * Z / fx against a plausible physical range, which needs no
size prior and is therefore scale-free.

CAUSE 2 -- the measurement is noisy, and n squares that noise.
`n = (r_meas / r_exp)^2`, so a +/-20% error in r_meas becomes +/-44% in n.
Smoothing r_meas before squaring is worth double what it looks like.
The observed r_meas swing of 12.7 -> 20.0 px is +/-22%, which alone produces
n excursions of +/-49% -- more than enough to cross any single threshold.

WHAT THIS MODULE DOES, in order, per track:
    1. associate this frame's blobs to persistent tracks (greedy NN in pixels)
    2. EMA-smooth r_meas and Z per track          (attacks cause 2)
    3. score the smoothed measurement             (mode picks cause 1's fix)
    4. Schmitt-trigger the score                  (no single threshold)
    5. N-of-M vote the trigger output             (no single frame decides)
    6. coast through misses before dropping       (survives occlusion)
    7. (ego_motion, with the camera pose) keep identity through arm motion:
       predict each track's pixel from its 3D point and the camera's own
       motion, retain it longer while the camera moves or the point is out of
       view, and give a reappearing fruit its old ID by 3D position, size and
       hue (also from recently retired tracks)

Deliberately independent of blob_track.Tracker, which ibvs_node uses to hold
its SERVO target. These are different jobs -- one decides "is this a fruit",
the other decides "is this MY fruit" -- and coupling them would mean a
detector tuning change could silently move the servo's target.

No ROS, no numpy-Kalman machinery: everything here is unit-testable from a
plain list of numbers. See test_blob_gate.py.
"""

import collections
import math

import numpy as np

# Gate modes.
GATE_N = 0          # legacy: n against a scalar size prior
GATE_RADIUS = 1     # measured physical radius against a physical range

ACCEPT = "ACCEPT"
REJECT = "REJECT"


def ema(prev, new, alpha):
    """Exponential moving average. alpha=1.0 disables smoothing entirely."""
    if prev is None:
        return new
    if new is None:
        return prev
    return (1.0 - alpha) * prev + alpha * new


class GateTrack(object):
    """One persistent blob, with its smoothed measurements and vote history."""

    __slots__ = ("id", "u", "v", "r_raw", "r", "z_raw", "z", "n", "r_obs",
                 "score", "votes", "state", "misses", "hits", "age",
                 "sol", "circ", "r_exp", "_zwin", "_rwin", "blob_idx",
                 "p_base", "hue", "pred", "out_of_view", "retired_at")

    def __init__(self, tid, u, v, window):
        self.id = tid
        # Index into THIS frame's blob list, or None if the track coasted.
        # The caller needs it to attach the track's identity to the pixel
        # geometry it came from when it builds the outgoing detection.
        self.blob_idx = None
        self.u = u
        self.v = v
        self.r_raw = None
        self.r = None            # smoothed r_meas, px
        self.z_raw = None
        self.z = None            # smoothed Z, m
        self.n = None
        self.r_obs = None        # smoothed measured physical radius, m
        self.score = None
        self.sol = None
        self.circ = None
        self.r_exp = None
        self.votes = collections.deque(maxlen=window)
        self.state = REJECT
        self.misses = 0
        self.hits = 0
        self.age = 0
        self._zwin = collections.deque(maxlen=5)
        self._rwin = collections.deque(maxlen=5)
        self.p_base = None       # last measured 3D centre, base frame (ego_motion)
        self.hue = None          # last blob mean hue, OpenCV 0..179
        self.pred = (u, v)       # where association expects it this frame, px
        self.out_of_view = False
        self.retired_at = None

    @property
    def accepted(self):
        return self.state == ACCEPT

    def pass_frac(self):
        if not self.votes:
            return 0.0
        return sum(1 for x in self.votes if x) / float(len(self.votes))


def _median(xs):
    s = sorted(x for x in xs if x is not None)
    if not s:
        return None
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


class GateBank(object):
    """Holds every live track and turns raw per-frame blobs into stable
    verdicts.

    All thresholds arrive through `configure()` so the caller can drive them
    from dynamic_reconfigure without this module importing ROS.
    """

    def __init__(self):
        self._next_id = 0
        self.tracks = []
        # Defaults mirror Detector.cfg; configure() overwrites all of them.
        self.mode = GATE_RADIUS
        self.n_hi = 0.40
        self.n_lo = 0.28
        self.r_obs_min_m = 0.008
        self.r_obs_max_m = 0.032
        self.r_obs_hyst_m = 0.003
        self.solidity_min = 0.90
        self.circ_min = 0.85
        self.shape_veto = False
        self.ema_alpha_r = 0.45
        self.ema_alpha_z = 0.35
        self.use_median = True
        self.vote_window = 5           # M
        self.vote_needed = 3           # N to acquire
        self.vote_drop = 2             # fall below this to release
        self.max_misses = 6
        self.assoc_radius_px = 45.0
        self.confirm_hits = 2
        # Identity through arm motion (v6 step 1, user decision 2026-10-28).
        # pick_place lost targets that were plainly visible: an eye-in-hand
        # camera moved, the fruit jumped past assoc_radius_px, the track
        # coasted out ("RETIRED after coasted 7 > max_misses 6") and the same
        # fruit came back under a new ID the sequencer never asked for.
        # False restores the pixel-only association. Needs `cam` in step().
        self.ego_motion = True
        self.max_misses_moving = 30     # retention while moving / out of view
        self.reassoc_radius_m = 0.02    # 3D gate for a reappearing fruit
        self.reassoc_size_tol = 0.3     # |dR_obs| / R_obs
        self.reassoc_hue_tol = 12.0     # OpenCV hue units, circular
        self.reassoc_memory_s = 300.0   # how long a retired track can return
        self.moving_eps_m = 0.002       # camera motion between frames that
        self.moving_eps_rad = 0.01      # counts as "moving"
        self.retired = []
        self.moving = False
        self._last_T = None

    def configure(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError("GateBank has no parameter %r" % (k,))
            setattr(self, k, v)
        for t in self.tracks:
            if t.votes.maxlen != self.vote_window:
                old = list(t.votes)[-self.vote_window:]
                t.votes = collections.deque(old, maxlen=self.vote_window)

    def reset(self):
        self.tracks = []
        self.retired = []
        self._last_T = None
        self.moving = False

    # ------------------------------------------------------------ ego-motion
    @staticmethod
    def _project(p_base, cam):
        """Base-frame point -> pixel through cam (T: camera->base 4x4,
        K: fx, fy, cx, cy). None if it is behind the camera."""
        T = cam["T"]
        p = T[:3, :3].T @ (np.asarray(p_base, float) - T[:3, 3])
        if p[2] <= 1e-6:
            return None
        fx, fy, cx, cy = cam["K"]
        return (fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy)

    @staticmethod
    def _deproject(b, cam):
        """A blob's centre (u, v, z) -> base-frame point, or None without z."""
        z = b.get("z")
        if z is None or z <= 0.0:
            return None
        fx, fy, cx, cy = cam["K"]
        p = np.array([(b["u"] - cx) * z / fx, (b["v"] - cy) * z / fy, z])
        T = cam["T"]
        return T[:3, :3] @ p + T[:3, 3]

    def _ego(self, cam):
        """Camera motion since the last frame and every track's predicted
        pixel. Returns whether ego-motion is active this frame."""
        if not (self.ego_motion and cam is not None):
            self.moving = False
            for t in self.tracks:
                t.pred, t.out_of_view = (t.u, t.v), False
            return False
        T = np.asarray(cam["T"], float)
        if self._last_T is not None:
            d = float(np.linalg.norm(T[:3, 3] - self._last_T[:3, 3]))
            c = (np.trace(self._last_T[:3, :3].T @ T[:3, :3]) - 1.0) / 2.0
            ang = math.acos(max(-1.0, min(1.0, c)))
            self.moving = d > self.moving_eps_m or ang > self.moving_eps_rad
        self._last_T = T.copy()
        w, h = cam["size"]
        for t in self.tracks:
            uv = self._project(t.p_base, cam) if t.p_base is not None else None
            if t.p_base is None:
                t.pred, t.out_of_view = (t.u, t.v), False
            elif uv is None:
                t.pred, t.out_of_view = (t.u, t.v), True
            else:
                t.pred = uv
                t.out_of_view = not (0.0 <= uv[0] < w and 0.0 <= uv[1] < h)
        return True

    def _similar(self, t, b, p, fx):
        """Size and hue gates for re-associating blob b (3D point p) to t."""
        if t.r_obs is not None and b.get("z"):
            r_new = b["r_meas"] * b["z"] / fx
            if abs(r_new - t.r_obs) > self.reassoc_size_tol * t.r_obs:
                return False, "R_obs %.1f vs %.1f mm" % (1e3 * r_new, 1e3 * t.r_obs)
        if t.hue is not None and b.get("hue") is not None:
            dh = abs(b["hue"] - t.hue) % 180.0
            dh = min(dh, 180.0 - dh)
            if dh > self.reassoc_hue_tol:
                return False, "hue %.1f vs %.1f" % (b["hue"], t.hue)
        return True, ""

    def _reassociate_3d(self, pairs, fresh, blobs, cam, fx, now):
        """Blobs the pixel pass left unmatched, against coasting and recently
        retired tracks by 3D distance (nearest first) within
        reassoc_radius_m, size and hue permitting. Returns pairs, fresh,
        events; a revived track rejoins self.tracks with its old ID."""
        self.retired = [t for t in self.retired
                        if now is None or t.retired_at is None
                        or now - t.retired_at <= self.reassoc_memory_s]
        cands = [(t, "COAST") for t, bi in pairs if bi is None and t.p_base is not None]
        cands += [(t, "LOST") for t in self.retired]
        opts = []
        for i in fresh:
            p = self._deproject(blobs[i], cam)
            if p is None:
                continue
            for t, kind in cands:
                d = float(np.linalg.norm(p - t.p_base))
                if d <= self.reassoc_radius_m and self._similar(t, blobs[i], p, fx)[0]:
                    opts.append((d, t.id, i, t, kind))
        events, used, taken = [], set(), set()
        for d, _tid, i, t, kind in sorted(opts, key=lambda o: o[:3]):
            if i in used or t.id in taken:
                continue
            used.add(i)
            taken.add(t.id)
            unseen = t.misses
            if kind == "COAST":
                pairs = [(x, i if x is t else bi) for x, bi in pairs]
            else:
                self.retired.remove(t)
                t.retired_at, t.misses = None, 0
                self.tracks.append(t)
                pairs.append((t, i))
            events.append((t.id, kind, "REASSOC", "3D d=%.4f m <= %.4f m after %d unseen "
                           "frame(s)" % (d, self.reassoc_radius_m, unseen)))
        return pairs, [i for i in fresh if i not in used], events

    # ------------------------------------------------------------ association
    def _associate(self, blobs):
        """Greedy nearest-neighbour in pixel space.

        Returns [(track, blob_index_or_None)] covering every live track, plus
        the indices of blobs that matched nothing.
        """
        unused = set(range(len(blobs)))
        pairs = []
        # Established tracks claim first, so a new fragment cannot steal a
        # confirmed fruit's identity.
        for t in sorted(self.tracks, key=lambda k: (-k.hits, k.id)):
            best_i, best_d = None, None
            for i in unused:
                b = blobs[i]
                d = ((b["u"] - t.pred[0]) ** 2 + (b["v"] - t.pred[1]) ** 2) ** 0.5
                if best_d is None or d < best_d:
                    best_d, best_i = d, i
            if best_i is not None and best_d <= self.assoc_radius_px:
                unused.discard(best_i)
                pairs.append((t, best_i))
            else:
                pairs.append((t, None))
        return pairs, sorted(unused)

    # ----------------------------------------------------------------- scoring
    def _score(self, t):
        """Map the smoothed measurement onto one scalar the trigger can use.

        GATE_N      -> n itself, compared against n_hi / n_lo.
        GATE_RADIUS -> signed margin inside the physical radius window, in
                       metres: positive inside, negative outside. The Schmitt
                       thresholds then become 0.0 (enter) and -r_obs_hyst_m
                       (leave), which is a plain distance and easy to reason
                       about.
        """
        if self.mode == GATE_N:
            return t.n
        if t.r_obs is None:
            return None
        return min(t.r_obs - self.r_obs_min_m, self.r_obs_max_m - t.r_obs)

    def _trigger(self, t, score):
        """Schmitt trigger: different threshold depending on current state."""
        if score is None:
            return None                      # no evidence this frame
        if self.mode == GATE_N:
            return score >= (self.n_lo if t.accepted else self.n_hi)
        return score >= (-self.r_obs_hyst_m if t.accepted else 0.0)

    def _shape_ok(self, t):
        if not self.shape_veto:
            return True
        if t.sol is not None and t.sol < self.solidity_min:
            return False
        if t.circ is not None and t.circ < self.circ_min:
            return False
        return True

    # -------------------------------------------------------------------- step
    def step(self, blobs, fx, r_prior_m, cam=None, stamp=None):
        """Advance one frame.

        blobs: list of dicts with keys u, v, r_meas (px), z (m or None),
               solidity, circ, optional hue -- the RAW per-frame measurements.
        fx:    focal length in px, from the intrinsics actually in use.
        r_prior_m: the believed fruit radius, used only in GATE_N mode.
        cam:   ego_motion only: {"T": camera->base 4x4 at this image,
               "K": (fx, fy, cx, cy), "size": (width, height)}; None keeps
               the pixel-only association.
        stamp: this frame's time, s (bounds reassoc_memory_s).

        Returns (events, tracks) where events is a list of
        (track_id, old_state, new_state, reason) for TRANSITIONS ONLY -- which
        is exactly what the caller should log at INFO.
        """
        events = []
        ego = self._ego(cam)
        pairs, fresh = self._associate(blobs)
        if ego:
            pairs, fresh, ev = self._reassociate_3d(pairs, fresh, blobs, cam, fx, stamp)
            events.extend(ev)

        for t, bi in pairs:
            t.age += 1
            t.blob_idx = bi
            if bi is None:
                t.misses += 1
                # A MISS IS NOT A VOTE AGAINST. This is the whole point of
                # coasting: "I could not see it" is not evidence that it is
                # not a fruit, and treating it as such re-creates the very
                # flap this class exists to remove -- four occluded frames
                # would drag any track back under vote_drop and release a
                # target the servo was mid-approach on.
                #
                # Caught by test_survives_occlusion_without_dropping, which
                # passed on ID stability while the state had silently fallen
                # to REJECT behind it.
                #
                # Retirement is max_misses' job, below, and nothing else's.
                pass
            else:
                b = blobs[bi]
                t.misses = 0
                t.hits += 1
                t.u, t.v = b["u"], b["v"]
                t.r_raw = b["r_meas"]
                t.z_raw = b.get("z")
                t.sol = b.get("solidity")
                t.circ = b.get("circ")
                if ego:
                    p = self._deproject(b, cam)
                    t.p_base = p if p is not None else t.p_base
                    t.hue = b.get("hue", t.hue)

                t._rwin.append(b["r_meas"])
                if b.get("z") is not None:
                    t._zwin.append(b["z"])

                # Median first (kills single-frame spikes), then EMA (kills
                # the remaining ripple). Median alone lags; EMA alone lets one
                # bad frame through. Together they are cheap and complementary.
                r_in = _median(t._rwin) if self.use_median else b["r_meas"]
                z_in = (_median(t._zwin) if self.use_median
                        else b.get("z"))
                t.r = ema(t.r, r_in, self.ema_alpha_r)
                if z_in is not None:
                    t.z = ema(t.z, z_in, self.ema_alpha_z)

                # Derived quantities, all from the SMOOTHED inputs so the
                # verdict and the logged numbers agree.
                if t.z is not None and t.z > 0.0 and fx > 0.0:
                    t.r_obs = t.r * t.z / fx
                    t.r_exp = fx * r_prior_m / t.z
                    t.n = (t.r / t.r_exp) ** 2 if t.r_exp > 0.0 else None
                else:
                    t.r_obs = t.r_exp = t.n = None

                score = self._score(t)
                t.score = score
                passed = self._trigger(t, score)
                if passed is not None:
                    t.votes.append(bool(passed) and self._shape_ok(t))

            # ---- N-of-M vote, with separate acquire and release counts -----
            n_pass = sum(1 for x in t.votes if x)
            old = t.state
            if t.state == REJECT:
                if t.hits >= self.confirm_hits and n_pass >= self.vote_needed:
                    t.state = ACCEPT
            else:
                if n_pass < self.vote_drop:
                    t.state = REJECT
            if t.state != old:
                events.append((t.id, old, t.state,
                               "%d/%d votes" % (n_pass, len(t.votes))))

        # ---- retire tracks that have coasted too long ----------------------
        # (ego_motion) a fruit the camera moved away from, or that is out of
        # view, is expected to be unseen: max_misses_moving applies instead.
        keep, dropped = [], []
        for t in self.tracks:
            lenient = ego and (self.moving or t.out_of_view)
            limit = self.max_misses_moving if lenient else self.max_misses
            if t.misses > limit:
                dropped.append((t, limit, lenient))
            else:
                keep.append(t)
        for t, limit, lenient in dropped:
            if t.accepted:
                events.append((t.id, ACCEPT, "LOST",
                               "coasted %d > %s %d"
                               % (t.misses, "max_misses_moving" if lenient else "max_misses",
                                  limit)))
            if ego and t.p_base is not None:
                t.retired_at = stamp
                self.retired.append(t)
        self.tracks = keep

        # ---- adopt genuinely new blobs -------------------------------------
        for i in fresh:
            b = blobs[i]
            t = GateTrack(self._next_id, b["u"], b["v"], self.vote_window)
            self._next_id += 1
            t.hits = 1
            t.blob_idx = i
            t.r_raw = t.r = b["r_meas"]
            t.z_raw = t.z = b.get("z")
            t.sol, t.circ = b.get("solidity"), b.get("circ")
            if ego:
                t.p_base, t.hue = self._deproject(b, cam), b.get("hue")
            t._rwin.append(b["r_meas"])
            if b.get("z") is not None:
                t._zwin.append(b["z"])
            if t.z is not None and t.z > 0.0 and fx > 0.0:
                t.r_obs = t.r * t.z / fx
                t.r_exp = fx * r_prior_m / t.z
                t.n = (t.r / t.r_exp) ** 2 if t.r_exp > 0.0 else None
            t.score = self._score(t)
            p = self._trigger(t, t.score)
            if p is not None:
                t.votes.append(bool(p) and self._shape_ok(t))
            self.tracks.append(t)

        return events, self.tracks

    def accepted_tracks(self):
        return [t for t in self.tracks if t.accepted]

    def summary(self):
        """One-line 1 Hz summary: counts and the locked track's numbers."""
        acc = self.accepted_tracks()
        parts = ["tracks=%d accepted=%d" % (len(self.tracks), len(acc))]
        for t in sorted(acc, key=lambda k: k.id)[:3]:
            parts.append(
                "T%d[r=%.1fpx R=%.1fmm n=%s %d/%d]"
                % (t.id, t.r or -1.0,
                   1000.0 * t.r_obs if t.r_obs else -1.0,
                   ("%.2f" % t.n) if t.n is not None else "n/a",
                   sum(1 for x in t.votes if x), len(t.votes)))
        return " ".join(parts)
