"""Increase CLIP score while preserving time coverage at all event lengths."""

import numpy as np


def ticks(values, span):
    t = np.asarray(values)
    if (
        t.ndim != 1
        or t.size < 1
        or t.dtype.kind not in "iu"
        or not isinstance(span, (int, np.integer))
        or not 0 < span <= 2**52
        or t[0] < 0
        or t[-1] >= span
        or np.any(t[:-1] >= t[1:])
    ):
        raise ValueError("expected distinct ascending integer ticks in [0,span)")
    return t.astype(np.int64)


def gap_sums(t, span):
    """Rowwise descending prefix sums of gaps, including the two edge gaps."""
    a = np.diff(t, axis=-1, prepend=0, append=span)
    return np.sort(a, axis=-1)[..., ::-1].cumsum(axis=-1)


def controls(z, initial, changed):
    """Unconstrained best time list at exactly the same number of replacements."""
    order = np.argsort(-np.asarray(z, float), kind="stable")
    keep = np.isin(order, initial)
    if not 0 <= changed <= min(len(initial), len(z) - len(initial)):
        raise ValueError("impossible overlap")
    return np.sort(np.r_[order[keep][: len(initial) - changed], order[~keep][:changed]])


def select(times, span, scores, initial):
    """Best feasible single swaps. Limit is fixed to the initial gap vector."""
    t = ticks(times, span)
    z = np.asarray(scores, dtype=np.float64)
    chosen = np.asarray(initial)
    if (
        z.shape != t.shape
        or not np.isfinite(z).all()
        or chosen.ndim != 1
        or chosen.dtype.kind not in "iu"
        or not 0 < len(chosen) <= len(t)
        or chosen.min() < 0
        or chosen.max() >= len(t)
        or len(set(chosen)) != len(chosen)
    ):
        raise ValueError("invalid scores or initial set")
    chosen = np.sort(chosen.astype(np.int64))
    limit = gap_sums(t[chosen], span)
    steps = 0
    while True:
        gain = z[:, None] - z[chosen][None, :]
        gain[chosen, :] = 0
        # Row-major nonzero order breaks exact ties by earlier incoming, then outgoing.
        entering, removed = np.nonzero(gain > 0)
        if not len(entering):
            break
        candidates = np.broadcast_to(t[chosen], (len(entering), len(chosen))).copy()
        candidates[np.arange(len(entering)), removed] = t[entering]
        candidates.sort(axis=1)
        ok = (gap_sums(candidates, span) <= limit).all(axis=1)
        if not ok.any():
            break
        best = np.argmax(np.where(ok, gain[entering, removed], -np.inf))
        chosen[removed[best]] = entering[best]
        chosen.sort()
        steps += 1
    return chosen, steps


def certified(a, b, span):
    """Independent certificate via all knots of both piecewise linear miss curves."""
    x, y = [
        np.diff(v, prepend=0, append=span) for v in (ticks(a, span), ticks(b, span))
    ]
    if len(x) != len(y):
        raise ValueError("different read counts")
    widths = np.unique(np.r_[0, x, y, span])[:, None]
    miss = lambda gaps: np.maximum(0, gaps - widths).sum(axis=1)
    return bool(np.all(miss(x) <= miss(y)))
