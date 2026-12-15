"""Order-statistic constraints for all recency windows, including both edges."""

import numpy as np

from script_core.gap_floor import gap_sums, ticks


def reference(ages, horizons):
    """Largest-k gaps in the anchor truncated to each supplied lookback."""
    h = np.asarray(horizons, dtype=np.int64).reshape(-1, 1)
    stops = np.minimum(h, ages)
    ends = np.column_stack((stops, h))
    gaps = np.diff(ends, axis=-1, prepend=0)
    return np.sort(gaps, axis=1)[:, ::-1].cumsum(axis=1)


def prefixes(ages, span):
    """Gap prefix sums at candidate ages and full span, for a batch of lists."""
    gaps = np.diff(ages, axis=1, prepend=0, append=span)
    n = gaps.shape[1]
    parts = gaps[:, None, :] * np.tri(n, dtype=np.int64)
    return np.sort(parts, axis=-1)[..., ::-1].cumsum(axis=-1)


def dominates(new, original, span):
    a, b = [span - ticks(v, span)[::-1] for v in (new, original)]
    if len(a) != len(b):
        raise ValueError("unequal read budgets")
    return bool(np.all(prefixes(a[None, :], span)[0] <= reference(b, np.r_[a, span])))


def select(times, span, scores, initial, mode="suffix"):
    t = ticks(times, span)
    z = np.asarray(scores, dtype=np.float64)
    base = np.sort(np.asarray(initial))
    if (
        mode not in ("coordinate", "suffix")
        or z.shape != t.shape
        or not np.isfinite(z).all()
        or base.ndim != 1
        or base.dtype.kind not in "iu"
        or not len(base)
        or base[0] < 0
        or base[-1] >= len(t)
        or len(set(base)) != len(base)
    ):
        raise ValueError("invalid selection inputs")
    base = base.astype(np.int64)
    current = base.copy()
    limit = gap_sums(t[base], span)
    if mode == "suffix":
        ref = reference(span - t[base[::-1]], span - t)
    steps = 0
    while True:
        gain = z[:, None] - z[current]
        gain[current] = 0.0
        entering, leaving = np.nonzero(gain > 0)
        if len(entering) == 0:
            break
        choices = np.tile(current, (len(entering), 1))
        choices[np.arange(len(entering)), leaving] = entering
        choices.sort(axis=1)
        # Short-duration suffixes require at least as many points in every tail.
        # Enforce the full-span bound separately to rule out long holes early.
        eligible = np.flatnonzero(np.all(choices >= base, axis=1))
        eligible = eligible[
            np.all(gap_sums(t[choices[eligible]], span) <= limit, axis=1)
        ]
        if not len(eligible):
            break
        ranked = eligible[
            np.argsort(-gain[entering[eligible], leaving[eligible]], kind="stable")
        ]
        if mode == "coordinate":
            current = choices[ranked[0]]
        else:
            for offset in range(0, len(ranked), 8):
                block = ranked[offset : offset + 8]
                ids = choices[block, ::-1]
                sums = prefixes(span - t[ids], span)[:, :-1]
                ok = np.flatnonzero(np.all(sums <= ref[ids], axis=(1, 2)))
                if len(ok):
                    current = choices[block[ok[0]]]
                    break
            else:
                break
        steps += 1
    return current, steps
