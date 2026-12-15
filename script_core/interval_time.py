"""Exact distribution of observed contiguous slot windows for a duration prior in seconds."""

import numpy as np


def timing_prior(times, total, durations):
    t = np.asarray(times, dtype=np.float64)
    d = np.sort(np.asarray(durations, dtype=np.float64))
    if (
        t.ndim != 1
        or d.ndim != 1
        or not len(t)
        or not len(d)
        or not np.isfinite(total)
        or not np.isfinite(t).all()
        or not np.isfinite(d).all()
        or t[0] < 0
        or t[-1] >= total
        or np.any(np.diff(t) <= 0)
        or d[0] <= 0
        or d[-1] >= total
    ):
        raise ValueError("bad times or duration scale")
    inv = 1 / (len(d) * (total - d))
    p = np.r_[inv[::-1].cumsum()[::-1], 0.0]
    q = np.r_[(inv * d)[::-1].cumsum()[::-1], 0.0]

    def excess(x):
        # E[max(D-x,0)/(T-D)] at all requested boundaries.
        k = np.searchsorted(d, x, side="right")
        return q[k] - x * p[k]

    # For i <= j, both[i,j] is the probability that both t_i and t_j are in the window.
    both = np.triu(
        excess(t[None, :] - t[:, None])
        - excess(t)[None, :]
        - excess(total - t)[:, None]
    )
    pad = np.pad(both, ((1, 0), (0, 1)))
    mass = np.triu(both - pad[:-1, :-1] - pad[1:, 1:] + pad[:-1, 1:])
    if mass.min() < -1e-10 or not 0 < mass.sum() <= 1.000000001:
        raise ArithmeticError("inconsistent interval law")
    mass = np.maximum(0, mass)
    return mass / mass.sum(), float(mass.sum())


def scale_prior(w):
    n = len(w)
    a, b = np.triu_indices(n)
    lengths = b - a
    sums = np.bincount(lengths, weights=w[a, b], minlength=n)
    z = np.zeros_like(w)
    z[a, b] = sums[lengths] / (n - lengths)
    return z


def reweight(s, w):
    scores = np.asarray(s, dtype=np.float64)
    if scores.shape != (len(w),) or not np.isfinite(scores).all():
        raise ValueError("score mismatch")
    z = (scores - scores.max()) / max(float(scores.std()), 1e-12)
    prefix = np.r_[0.0, np.exp(z).cumsum()]
    a, b = np.nonzero(w)
    mass = np.zeros_like(w)
    mass[a, b] = w[a, b] * (prefix[b + 1] - prefix[a]) / (b + 1 - a)
    return mass / mass.sum()
