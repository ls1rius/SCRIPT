"""Vectorized readouts over independent 192-slot snapshots. No use of future rows."""

import numpy as np


def policies(scores):
    z = np.asarray(scores, dtype=float)
    if z.ndim != 2 or z.shape[1] != 192 or not np.isfinite(z).all():
        raise ValueError("invalid score matrix")
    n = len(z)
    order = np.argsort(-z, axis=1, kind="stable")
    history = np.argsort(-z[:, :160], axis=1, kind="stable")[:, :16]
    tail = 160 + np.argsort(-z[:, 160:], axis=1, kind="stable")[:, :16]
    blocks = z[:, 160:].reshape(n, 4, 8)
    best = 160 + 8 * np.arange(4) + np.argmax(blocks, axis=2)
    forced = z.copy()
    rows = np.arange(n)[:, None]
    forced[rows, best] = np.inf
    chosen = np.argsort(-forced, axis=1, kind="stable")[:, :16]
    counts = (chosen >= 160).sum(1, keepdims=True)
    ranks = np.arange(16)
    matched = np.where(ranks < 16 - counts, history, tail[rows, (ranks + counts) % 16])
    # Replicate previous mixed reader with 8 mandatory global scores.
    used = np.zeros_like(z, dtype=bool)
    used[rows, order[:, :8]] = True
    bins = 160 + np.arange(8)[:, None] * 4 + np.array([1, 2, 0, 3])
    free = ~used[:, bins]
    first = bins[np.arange(8), free.argmax(-1)]
    valid = free.any(-1)
    grid = np.broadcast_to(rows, valid.shape)
    used[grid[valid], first[valid]] = True
    left = 16 - used.sum(1, keepdims=True)
    fill = ~used[rows, tail]
    take = fill & (fill.cumsum(1) <= left)
    used[np.broadcast_to(rows, take.shape)[take], tail[take]] = True
    assert (used.sum(1) == 16).all()
    mid = np.broadcast_to(np.arange(163, 192, 8), (n, 4))
    methods = {
        "global": order[:, :16],
        "adaptive": chosen,
        "matched": matched,
        "mixed": used.nonzero()[1].reshape(n, 16),
        "recent": tail,
        "history": history,
        "stratified": np.column_stack([history[:, :12], best]),
        "center": np.column_stack([history[:, :12], mid]),
    }
    return {m: np.sort(v, axis=1) for m, v in methods.items()}


def hit_curves(times, scores, lo, hi):
    t = np.asarray(times)
    if t.shape != scores.shape or (np.diff(t, axis=1) <= 0).any() or not lo < hi:
        raise ValueError("bad interval or timestamps")
    inside = (t >= lo) & (t < hi)
    available = inside.any(1)
    if np.any(available[1:] & ~available[:-1]):
        raise ValueError("evicted frames have reappeared")
    selected = policies(scores)
    hits = {
        m: np.take_along_axis(inside, ids, axis=1).any(1) for m, ids in selected.items()
    }
    return {"available": available, **hits}, selected
