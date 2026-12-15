"""Prefix retention and matched placement for integer-second time grids."""

from bisect import bisect_left
from functools import lru_cache

from script_core.online_retention import spread

BINS = {
    "under10": (0, 600),
    "10to30": (600, 1800),
    "30to60": (1800, 3600),
    "over60": (3600, None),
}
DELAYS = (0, 60, 600, 1800)
CAPS = (16, 64, 192)


def age_group(age):
    for key, (left, right) in BINS.items():
        if left <= age and (right is None or age < right):
            return key
    raise ValueError("negative age")


@lru_cache(maxsize=4096)
def sites(n, k):
    return tuple(spread(n, k))


def covers(n, k, lo, hi):
    if not 0 <= lo < hi <= n:
        raise ValueError("window outside prefix")
    s = sites(n, k)
    return bisect_left(s, lo) < bisect_left(s, hi)


def placement(n, k, width, group=None):
    """Exact fraction of possible starts touching a retained second.

    For a start s, age=n-s-width. Restrict to s in [left, right],
    then count the union of [t-width+1, t] over all retained ordinals t.
    """
    if not 0 < width <= n:
        raise ValueError("window outside stream")
    left, right = 0, n - width
    if group is not None:
        a, b = BINS[group]
        if b is not None:
            left = max(left, n - width - b + 1)
        right -= a
    if right < left:
        raise ValueError("no possible placements")
    total = 0
    prior = left - 1
    for t in sites(n, k):
        lo = max(left, t - width + 1, prior + 1)
        hi = min(t, right)
        if lo <= hi:
            total += hi - lo + 1
            prior = hi
    return total / (right - left + 1)


def trace(n, k, lo, hi):
    first = covers(hi, k, lo, hi)
    last = covers(n, k, lo, hi)
    if last and not first:
        raise ValueError("resurrected event")
    evicted_after = None
    if first and not last:
        a, b = hi, n
        while b - a > 1:
            mid = (a + b) // 2
            if covers(mid, k, lo, hi):
                a = mid
            else:
                b = mid
        evicted_after = b - hi
        assert covers(b - 1, k, lo, hi) and not covers(b, k, lo, hi)
    delayed = {str(d): covers(hi + d, k, lo, hi) for d in DELAYS if hi + d <= n}
    assert all(
        v == (first and (evicted_after is None or int(t) < evicted_after))
        for t, v in delayed.items()
    )
    return {
        "at_end_of_event": first,
        "at_query": last,
        "evicted_after_s": evicted_after,
        "delays": delayed,
        "expected": placement(n, k, hi - lo),
        "age_matched": placement(n, k, hi - lo, age_group(n - hi)),
    }
