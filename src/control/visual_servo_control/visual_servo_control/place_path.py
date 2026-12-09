"""Defect #19: how far to back out of the canopy before the place transit.

Every pickable fruit lies at radius >= reach_min_m from the base axis (the
reach shell), so a jaw at radius r_clear = reach_min_m - 2 R is in front of
every pickable fruit's front surface. The jaw backs out along the pick's own
approach axis (the way it came in, which is known to be free) until it gets
there; an approach with no radial component backs straight up by 2 R instead.
"""
import numpy as np


def backout_vector(jaw, approach, r_clear, fruit_radius_m):
    """Displacement for the jaw (zero if it is already clear or no approach is known)."""
    jaw = np.asarray(jaw, float)
    r_now = float(np.hypot(jaw[0], jaw[1]))
    if approach is None or r_now <= r_clear:
        return np.zeros(3)
    a = np.asarray(approach, float)
    e_r = np.array([jaw[0], jaw[1], 0.0]) / max(r_now, 1e-9)
    inward = float(a @ e_r)               # how fast a move along -approach reduces r
    if inward > 1e-3:
        return -a * (r_now - r_clear) / inward
    return np.array([0.0, 0.0, 2.0 * fruit_radius_m])


def radial_clear_point(jaw, r_clear):
    """D-104: the point at radius r_clear on the jaw's own azimuth and height
    (the jaw itself when it is already inside r_clear or on the axis)."""
    jaw = np.asarray(jaw, float)
    r_now = float(np.hypot(jaw[0], jaw[1]))
    if r_now <= r_clear or r_now < 1e-9:
        return jaw.copy()
    out = jaw.copy()
    out[:2] *= float(r_clear) / r_now
    return out


def rim_approach_z(mount_z, z_rim, fruit_radius_m):
    """D-106: jaw height for the transit goal over the bucket: the rim plane
    (mount z + z_rim, both from /robot_description) plus one fruit diameter,
    so a carried fruit whose centre is up to one radius below the jaw centre
    is above the rim."""
    return float(mount_z) + float(z_rim) + 2.0 * float(fruit_radius_m)


def spread_drop_offset(half_x, half_y, fruit_radius_m, wall_clear_m, previous, reachable=None):
    """Implements Eq. (67) (D-96): the next release point on the bucket floor,
    as an (x, y) offset from the bucket centre in the bucket's frame.

    Candidates are a lattice of pitch 2R (one fruit diameter) whose points stay
    R + wall_clear_m inside each wall: a fruit centred there clears the wall by
    wall_clear_m (the caller passes the drop pose's own clearance; the drop
    pose then checks the rim against the gripper with the fruit in it). The chosen point maximises its distance to
    the nearest previous release; ties go to the point nearest the centre, so
    the first release is at the centre (as D-87). `reachable(offset) -> bool`
    filters candidates the arm cannot release over. Returns (offset, detail);
    offset is (0, 0) when no candidate exists or none is reachable.
    """
    pitch = 2.0 * float(fruit_radius_m)
    lim = (float(half_x) - fruit_radius_m - wall_clear_m, float(half_y) - fruit_radius_m - wall_clear_m)
    if pitch <= 0.0 or min(lim) < 0.0:
        return np.zeros(2), ("no spread: interior half %.3f x %.3f m < R %.4f + clearance %.3f m"
                             % (half_x, half_y, fruit_radius_m, wall_clear_m))
    axes = []
    for L in lim:
        n = int(np.floor(L / pitch + 1e-9))
        axes.append(np.arange(-n, n + 1) * pitch)
    cand = np.array([(x, y) for x in axes[0] for y in axes[1]], float)
    prev = np.asarray(previous, float).reshape(-1, 2)
    if len(prev):
        sep = np.min(np.linalg.norm(cand[:, None, :] - prev[None, :, :], axis=2), axis=1)
    else:
        sep = np.full(len(cand), np.inf)
    order = np.lexsort((np.linalg.norm(cand, axis=1), -sep))
    for i in order:
        if reachable is None or reachable(cand[i]):
            return cand[i], ("spread: %d candidates at pitch 2R %.3f m within +/-%.3f x %.3f m; "
                             "chose (%+.3f, %+.3f), %.3f m from the nearest of %d earlier releases"
                             % (len(cand), pitch, lim[0], lim[1], cand[i][0], cand[i][1],
                                sep[i] if np.isfinite(sep[i]) else float("nan"), len(prev)))
    return np.zeros(2), "no spread: none of %d candidates reachable" % len(cand)
