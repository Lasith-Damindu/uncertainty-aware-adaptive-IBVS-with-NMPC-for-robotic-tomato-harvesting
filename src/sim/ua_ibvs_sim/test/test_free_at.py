"""D-100 (b): free_at starts the settle window when the fruit leaves the jaw."""
from ua_ibvs_sim.grasp_scoring import free_at, settled_at

R = 0.0193          # crop radius (anchor table meta.fruit_radius_m)
D_JAW = 0.0115      # MEASURED D-99 mod4 seed 3: jaw-fruit distance in the opening jaw
T_IN_JAW = 0.77     # MEASURED there: release command -> fruit leaves the jaw
DT = 0.05           # scorer settle_rate_hz 20


def _trace():
    """Fruit at rest in the jaw for T_IN_JAW, then on the floor 0.053 m away."""
    n = int(round(3.0 / DT))
    out = []
    for i in range(n):
        t = i * DT
        out.append((t, D_JAW if t < T_IN_JAW else 0.053))
    return out


def test_free_after_in_jaw_rest():
    t = free_at(_trace(), R)
    assert t is not None and T_IN_JAW <= t < T_IN_JAW + DT + 1e-9


def test_welded_fruit_never_free():
    # a weld is rigid: the offset does not change while the jaw moves
    assert free_at([(i * DT, D_JAW) for i in range(200)], R) is None


def test_small_settle_in_jaw_is_not_free():
    # a few mm of settling between the pads is under one radius
    assert free_at([(0.0, D_JAW), (DT, D_JAW + 0.5 * R)], R) is None


def test_settle_from_free_skips_in_jaw_rest():
    # positions: in the jaw (static) then on the floor (static); the D-98 bug
    # settled on the in-jaw rest at ~window; trimmed at free it settles later
    dists = _trace()
    pos = [(t, (0.0, 0.0, 1.821 if t < T_IN_JAW else 1.778)) for t, _ in dists]
    window, tol = 0.5, 0.002
    assert settled_at(pos, window, tol) < T_IN_JAW          # the D-99 defect
    tf = free_at(dists, R)
    ts = settled_at([p for p in pos if p[0] >= tf], window, tol)
    assert ts is not None and ts >= tf + window - DT
