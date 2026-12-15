"""Privileged retrieval intervention. Always mask relative to the target."""

import numpy as np

from script_core.capacity_curve import top16

PAIRS = {
    "base": ("high16", "rotated"),
    **{k: (k, k + "_donor") for k in ("exact", "gap", "far")},
}
ARMS = [a for pair in PAIRS.values() for a in pair]


def select(times, bounds, own, donor):
    lo, hi = bounds
    if not 1 <= hi - lo <= 60 or len(times) != 192 or times != sorted(set(times)):
        raise ValueError("invalid interval or state")
    if np.shape([own, donor]) != (2, 192) or not np.isfinite([own, donor]).all():
        raise ValueError("invalid scores")
    exact = {i for i, t in enumerate(times) if lo <= t < hi}
    gap = {i for i, t in enumerate(times) if lo - 120 <= t < hi + 120}
    if not gap:
        raise ValueError("missing neighborhood")
    start = min(gap)
    shift = start + 80 if start < 80 else start - 80
    far = set(range(shift, shift + len(gap)))
    if far & gap or max(far) >= 192:
        raise ValueError("invalid shifted block")
    masks = {"base": set(), "exact": exact, "gap": gap, "far": far}
    chosen = {}
    for kind, mask in masks.items():
        allowed = [i for i in range(192) if i not in mask]
        for name, scores in zip(PAIRS[kind], (own, donor)):
            chosen[name] = top16(times, scores, allowed)
    return chosen, {k: sorted(v) for k, v in masks.items()}
