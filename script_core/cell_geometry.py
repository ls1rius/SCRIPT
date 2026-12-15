"""Exact event-start coverage of fixed timestamp lists, independent of the reader."""

import numpy as np


def coverage(times, duration, span, *, cyclic=False):
    """Lengths of start intervals where one or more timestamps would be included."""
    v = np.asarray(times, float)
    if (
        v.ndim < 1
        or v.shape[-1] == 0
        or not np.isfinite(v).all()
        or not np.isfinite([duration, span]).all()
        or not 0 <= duration <= span
        or span <= 0
        or np.any(v < 0)
        or np.any(v >= span)
        or np.any(np.diff(v, axis=-1) <= 0)
    ):
        raise ValueError("invalid temporal support")
    if duration == span:
        return np.ones(v.shape[:-1])
    if duration == 0:
        return np.zeros(v.shape[:-1])
    if cyclic:
        gaps = np.diff(v, axis=-1, append=v[..., :1] + span)
        return np.minimum(duration, gaps).sum(axis=-1) / span
    # A timestamp t covers starts in (t-d, t]. Earlier intervals end at the
    # previous timestamp, so only the portion to its right can be new.
    prev = np.concatenate((np.zeros_like(v[..., :1]), v[..., :-1]), axis=-1)
    left = np.maximum(prev, v - duration)
    right = np.minimum(v, span - duration)
    return np.maximum(right - left, 0).sum(axis=-1) / (span - duration)


def recenter(lo, hi, span, width):
    if (
        not np.isfinite([lo, hi, span, width]).all()
        or not 0 <= lo < hi <= span
        or not 0 < width <= span
    ):
        raise ValueError("invalid event")
    start = min(max(0.0, (lo + hi - width) / 2), span - width)
    return start, start + width


def own_other(a, i):
    a = np.asarray(a, float)
    if a.ndim != 2 or not 0 <= i < len(a) or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("expected at least two donors")
    return np.stack((a[i], np.delete(a, i, axis=0).mean(axis=0)))
