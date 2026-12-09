"""Statistics for the readiness experiments (Phase 6), one place.

Rates: Wilson 95 % interval. Paired success: exact McNemar (binomial test on
the discordant pairs). Paired continuous: Wilcoxon signed-rank plus a
bootstrap 95 % CI of the median paired difference.
"""
import math

import numpy as np
from scipy import stats as S


def wilson(k, n, z=1.959963984540054):
    """(rate, lo, hi) Wilson score interval; (None, None, None) for n = 0."""
    if n == 0:
        return None, None, None
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(a, b):
    """Paired booleans a, b. Returns dict(b10 = a only, b01 = b only, p two-sided)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = 1.0 if n10 + n01 == 0 else float(S.binomtest(n10, n10 + n01, 0.5).pvalue)
    return dict(a_only=n10, b_only=n01, p=p)


def bootstrap_median_ci(d, n_boot=10000, alpha=0.05, seed=0):
    d = np.asarray(d, float)
    if d.size == 0:
        return None, None
    r = np.random.default_rng(seed)
    m = np.median(r.choice(d, (n_boot, d.size), replace=True), axis=1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))


def paired_continuous(x, y):
    """x, y paired (None/NaN pairs dropped). d = y - x: median, bootstrap CI, Wilcoxon p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    d = y[ok] - x[ok]
    if d.size == 0:
        return dict(n=0)
    lo, hi = bootstrap_median_ci(d)
    p = None
    if np.any(d != 0):
        p = float(S.wilcoxon(d, zero_method="wilcox").pvalue)
    return dict(n=int(d.size), median_diff=float(np.median(d)), ci95=[lo, hi], wilcoxon_p=p)
