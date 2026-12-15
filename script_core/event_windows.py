"""Offline diagnosis with event labels, strictly separate from blind retention."""

import random
from bisect import bisect_left


def nearest(times, t):
    pos = bisect_left(times, t)
    return min(
        max(0, pos - 1), min(len(times) - 1, pos), key=lambda j: abs(times[j] - t)
    )


def fill(n, baseline, required, capacity=16):
    """Keep a common dispersed background. Remove closest redundant sites first."""
    required = set(required)
    if len(required) > capacity or min(required) < 0 or max(required) >= n:
        raise ValueError("invalid required sites")
    kept = set(baseline) | required
    if len(baseline) != capacity or len(set(baseline)) != capacity:
        raise ValueError("invalid baseline")
    while len(kept) > capacity:
        drop = min(
            kept - required, key=lambda j: (min(abs(i - j) for i in required), j)
        )
        kept.remove(drop)
    return sorted(kept)


def windows(times, spans, baseline, seed):
    """Hold the centers constant. Compare two extra local observations vs dispersed context."""
    n = len(times)
    if not spans or 3 * len(spans) > len(baseline) or n < len(baseline):
        raise ValueError("span count exceeds budget")
    centers = []
    adjacent = set()
    wide = set()
    for a, b in spans:
        if not 0 <= a < b:
            raise ValueError("invalid interval")
        c = nearest(times, (a + b) / 2)
        centers.append(c)
        lo = min(max(0, c - 1), n - 3)
        adjacent.update(range(lo, lo + 3))
        # Boundary view, centered on the same event. Use distinct frames even on very short spans.
        wide.update(
            [
                c,
                max(0, min(c - 1, nearest(times, a))),
                min(n - 1, max(c + 1, nearest(times, b))),
            ]
        )
    capacity = len(baseline)

    def pack(indices):
        return fill(n, baseline, indices, capacity)

    single = pack(centers)
    triple = pack(adjacent)
    # Random contiguous blocks with the same number of runs, matched to the
    # annotated centers' relative layout by translating the entire pattern.
    shift = random.Random(seed).randint(-min(adjacent), n - 1 - max(adjacent))
    return {
        "single": single,
        "adjacent": triple,
        "boundary": pack(wide),
        "shifted": pack([i + shift for i in adjacent]),
    }
