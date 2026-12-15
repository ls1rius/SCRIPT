"""Keep the selected history; balance distances for uniformly located event ends."""

from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np


@lru_cache(maxsize=600)
def positions(q, h, width=32):
    """All optimal chronological q-tuples in [0,width), history last at -h."""
    if not 0 <= q <= width or h < 1 or width < 1:
        raise ValueError("invalid geometry")
    if not q:
        return ((),)
    # First gap cannot be less than h. If it binds, place the first
    # recent sample at zero. Remaining gaps differ by at most one.
    bound = h * q > width
    count, total = (q, width) if bound else (q + 1, width + h)
    small, extra = divmod(total, count)
    options = []
    for longer in combinations(range(count), extra):
        current = 0 if bound else -h
        seq = [0] if bound else []
        for j in range(count - 1):
            current += small + (j in longer)
            seq.append(current)
        options.append(tuple(seq))
    return tuple(sorted(options))


@lru_cache(maxsize=600)
def table(q, h):
    out = np.asarray(positions(q, h), dtype=np.int32)
    out.flags.writeable = False
    return out


def allocate(order, slots, scores):
    """order is the global chronological top16 (including any history)."""
    history = order[order < 160]
    q = 16 - len(history)
    if not q:
        return (
            history,
            table(0, 32),
            {k: order for k in ("endpoint", "left", "strata", "opening")},
        )
    h = min(32, int(slots[160] - slots[history[-1]])) if len(history) else 32
    candidates = table(q, h)
    recent = scores[160:]
    best = candidates[int(recent[candidates].sum(axis=1).argmax())]
    edges = [32 * i // q for i in range(q + 1)]
    strata = [a + int(np.argmax(recent[a:b])) for a, b in pairwise(edges)]
    original = order[-q:] - 160
    # Force just the oldest tail position at the expense of the
    # lowest-scoring recent member. Keep earlier indices in ties.
    start = original.copy()
    if start[0] != 0:
        j = q - 1 - int(recent[start[::-1]].argmin())
        start[j] = 0
        start.sort()
    variants = {
        "endpoint": best,
        "left": edges[:-1],
        "strata": strata,
        "opening": start,
    }
    return (
        history,
        candidates,
        {
            k: np.concatenate((history, 160 + np.asarray(v)))
            for k, v in variants.items()
        },
    )


def readout(slots, scores):
    slots = np.asarray(slots)
    z = np.asarray(scores, float)
    if (
        slots.shape != (192,)
        or slots.dtype.kind not in "iu"
        or np.any(np.diff(slots.astype(np.int64)) <= 0)
        or int(slots[-1]) - int(slots[160]) != 31
        or z.shape != (192,)
        or not np.isfinite(z).all()
    ):
        raise ValueError("expected W32 bank and finite scores")
    order = np.sort(np.argsort(-z, kind="stable")[:16])
    history, options, selections = allocate(order, slots, z)
    return history, options, {"global": order, **selections}
