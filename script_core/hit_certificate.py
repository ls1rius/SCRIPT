"""Minimum subset of a ranked list preserving every hit on windows of width >= m."""

from bisect import bisect_right
from functools import lru_cache
from operator import index


def protect(raw, n, m):
    """Return the lexicographically best rank vector among minimum hitting sets."""
    raw = tuple(map(index, raw))
    if (
        not raw
        or len(set(raw)) != len(raw)
        or min(raw) < 0
        or max(raw) >= n
        or not 1 <= m <= n
    ):
        raise ValueError("invalid ranked list or window width")
    starts = sorted(
        {s for t in raw for s in range(max(0, t - m + 1), min(t, n - m) + 1)}
    )

    @lru_cache(None)
    def solve(i):
        if i == len(starts):
            return ()
        s = starts[i]
        # A point in the first remaining window covers each subsequent window
        # up through the last start <= point. Later windows form a suffix.
        options = []
        for r, t in enumerate(raw):
            if s <= t < s + m:
                tail = solve(bisect_right(starts, t))
                options.append(tuple(sorted((r, *tail))))
        return min(options, key=lambda seq: (len(seq), seq))

    return [raw[r] for r in solve(0)]


def fill(anchors, ranking, budget):
    anchors = list(anchors)
    if not 0 <= len(anchors) <= budget or len(set(anchors)) != len(anchors):
        raise ValueError("invalid anchors")
    selected = list(dict.fromkeys([*anchors, *ranking]))[:budget]
    if len(selected) != budget:
        raise ValueError("short ranking")
    return sorted(selected)


def covers(raw, selected, n, m):
    """Independent coverage certificate via maximal consecutive unread gaps."""
    blocked = set(selected)
    if not 1 <= m <= n or not set(raw) | blocked <= set(range(n)):
        raise ValueError("invalid domain")
    for t in raw:
        if t in blocked:
            continue
        a = max((x for x in blocked if x < t), default=-1)
        b = min((x for x in blocked if x > t), default=n)
        if b - a - 1 >= m:
            return False
    return True
