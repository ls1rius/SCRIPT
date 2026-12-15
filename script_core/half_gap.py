"""Causal half-prefix coverage, with exact integer geometric timestamps.

Frame ordinals are zero based. The first ceil(n/2) frames form the window.
Only r early frames can be shown, and m further frames can be retained.
"""

import itertools
from functools import lru_cache

SETTINGS = ((8, 1), (8, 2), (8, 3), (16, 6))


@lru_cache(4096)
def point(k, m):
    """floor(2**(k/m)) exactly. No floating-point rounding at power boundaries."""
    if k < 0 or m <= 0:
        raise ValueError("invalid geometric point")
    x = 1 << k
    lo = 1 << (k // m)
    if k % m == 0:
        return lo
    hi = lo * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**m <= x:
            lo = mid
        else:
            hi = mid
    return lo


def last(h, m):
    """Largest k for which floor(2**(k/m)) < h."""
    return (h**m - 1).bit_length() - 1


def ages(k, r, m):
    if (r, m) not in SETTINGS:
        raise ValueError("unsupported pair")
    if r == 8 and m <= 2:
        return tuple(range(7))
    # After age m+1, thin by parity of the mark's original exponent.
    first = m + 2 + (k - m) % 2
    return (*range(m + 2), *(first + 2 * j for j in range(r - m - 3)))


@lru_cache(16384)
def marks(n, r, m):
    if n < 1:
        raise ValueError("empty stream")
    h = (n + 1) // 2
    k = last(h, m)
    early = {0} | {point(k - d, m) for d in ages(k, r, m) if k >= d}
    waiting = {point(j, m) for j in range(k + 1, last(n, m) + 1)}
    return tuple(sorted(early)), tuple(sorted(waiting))


def advance(old, n, r, m):
    """No input but previous slots, new index, and policy constants."""
    early, waiting = marks(n, r, m)
    h = (n + 1) // 2
    available = set(old) | {n - 1}
    wanted = set(early) | set(waiting)
    if h <= r:
        wanted.update(range(min(n, r)))
    else:
        # Integer coincidences during startup. Fill only from still-live slots.
        extra = sorted(i for i in available - wanted if i < h)
        wanted.update(extra[: r - len(early)])
    if (
        not wanted <= available
        or len(wanted) > r + m
        or sum(i < h for i in wanted) != min(r, h)
    ):
        raise ValueError("invalid transition")
    return tuple(sorted(wanted))


def gap(n, shown):
    h = (n + 1) // 2
    points = sorted({i for i in shown if 0 <= i < h})
    return max(j - i - 1 for i, j in zip([-1] + points, points + [h], strict=True))


def guaranteed(n, shown, m):
    # U/h <= 1 - 2**(-1/m)
    h = (n + 1) // 2
    return 2 * (h - gap(n, shown)) ** m >= h**m


def check_cycle(r, m):
    """Finite age certificate for all post-startup phases."""
    for k in (100, 101):
        a = ages(k, r, m)
        prev = ages(k - 1, r, m)
        if not (
            len(set(a)) == r - 1 and a[0] == 0 and set(a[1:]) <= {d + 1 for d in prev}
        ):
            raise ValueError("noncausal ages")
        # a^D <= 1-a for a=2**(-1/m), via a rational upper bound on a.
        p = point(40 * m - 1, m) + 1
        q = 1 << 40
        assert 2 * p**m >= q**m
        if p ** a[-1] > (q - p) * q ** (a[-1] - 1):
            raise ValueError("initial gap")
        for i, j in itertools.pairwise(a):
            if not (j == i + 1 or (j == i + 2 and i >= m)):
                raise ValueError("interior gap")
    return True
