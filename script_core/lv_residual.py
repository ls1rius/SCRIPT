"""Question-conditioned correction for recurring actor and scene contexts."""

from collections import Counter
import numpy as np


def groups(memory, ordinals):
    raw = []
    history = []
    confirmed = []
    for i in ordinals:
        recent = [memory.at(j) for j in range(i, max(-1, i - 5), -1)]
        pair = recent[0][1:3]
        raw.append(pair)
        # Counter preserves insertion order, newest observation first.
        mode = Counter(r[1:3] for r in recent).most_common(1)[0][0]
        history.append(mode)
        state = recent[0][6:8]
        confirmed.append(state if all(state) else mode)
    h = len(history) // 2
    return dict(A=raw, H=history, X=history[h:] + history[:h], P=confirmed)


def residual(values, tags):
    """Subtract group offset, leaving the candidate out of its group."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or len(tags) != v.shape[1]:
        raise ValueError("slots")
    unique, idx, n = np.unique(tags, axis=0, return_inverse=True, return_counts=True)
    idx = idx.reshape(-1)
    centered = v - v.mean(axis=1, keepdims=True)
    sums = np.zeros((len(unique), len(v)))
    np.add.at(sums, idx, centered.T)
    return v - (sums[idx].T - centered) / (n[idx] + 3)


def project(query, keys, basis):
    axis = np.mean(basis, axis=0, dtype=np.float64)
    if not np.any(axis):
        return query.astype(float) @ keys.astype(float).T
    axis /= np.linalg.norm(axis)
    q = query.astype(float)
    return (q - (q @ axis)[:, None] * axis) @ keys.astype(float).T
