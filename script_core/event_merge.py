"""Causal eviction on chronological Key8 slots. No inter-arrival scratch state."""

import numpy as np


def victim(stamps, keys, semantic=True):
    """Include the incoming slot last. Protect both endpoints."""
    gaps = np.diff(np.asarray(stamps, dtype=np.float64))
    if len(gaps) < 2 or np.any(gaps <= 0):
        raise ValueError("need three or more increasing timestamps")
    if semantic:
        x = np.asarray(keys, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(stamps):
            raise ValueError("key shape")
        norm = np.sqrt(np.einsum("ij,ij->i", x, x))
        if not np.all(norm > 0):
            raise ValueError("empty key")
        cos = np.einsum("ij,ij->i", x[:-1], x[1:]) / (norm[:-1] * norm[1:])
        gaps *= 1 + 4 * (1 - np.clip(cos, -1, 1))
    return 1 + int(np.argmin(gaps[:-1] * gaps[1:]))


def retain(stamps, keys, semantic, capacity=192):
    """Replay indices stand for fixed slots, never read any evicted keys."""
    live = []
    for i in range(len(stamps)):
        live.append(i)
        if len(live) > capacity:
            live.pop(victim(stamps[live], keys[live] if semantic else None, semantic))
    return live
