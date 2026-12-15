"""Fuse retrieval and single-frame relevance. Input order is chronological."""

import numpy as np


def standardize(x):
    s = np.asarray(x, dtype=np.float64)
    if s.shape != (192,) or not np.isfinite(s).all():
        raise ValueError("expected 192 finite scores")
    return (s - s.mean()) / max(s.std(), 1e-12)


def select(clip, logits):
    y = np.asarray(logits, dtype=np.float64)
    if y.shape != (192, 2) or not np.isfinite(y).all():
        raise ValueError("expected 192 pairs of logits")
    margin = y[:, 0] - y[:, 1]
    fused = standardize(clip) + standardize(margin)

    def order(s):
        return np.argsort(-np.asarray(s), kind="stable").tolist()

    base = order(clip)
    full = order(fused)
    result = {"raw": base, "fused": full, "vlm": order(margin)}
    # Reverse the secondary key only, never the margins themselves.
    result["late"] = sorted(range(192), key=lambda j: (-margin[j], -j))
    for n in (32, 64):
        keep = set(base[:n])
        result["top" + str(n)] = [j for j in full if j in keep]
    result["one"] = base[:15] + [next(j for j in full if j not in base[:16])]
    return {k: r[:32] for k, r in result.items()}
