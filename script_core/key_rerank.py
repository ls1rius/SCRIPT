"""Rerank a fixed shortlist from the visible packets. No extra persistent keys."""

from math import comb

import numpy as np


def ordered(a):
    values = np.asarray(a, dtype=np.float64)
    if values.shape != (192,) or not np.isfinite(values).all():
        raise ValueError("invalid cosine scores")
    return np.argsort(-values, kind="stable").tolist()


def shortlist(keys, lookup):
    ranks = ordered(keys)
    selected = ranks[:32]
    second = np.asarray(lookup(selected.copy()), dtype=np.float64)
    if second.shape != (32,) or not np.isfinite(second).all():
        raise ValueError("expected 32 local scores")
    return sorted(selected), sorted(
        np.asarray(selected)[
            np.lexsort((selected, -(np.asarray(keys)[selected] + second)))[:16]
        ].tolist()
    )


def controls(keys, low):
    a, b = ordered(keys), ordered(low)
    alt = list(dict.fromkeys(j for pair in zip(a, b, strict=True) for j in pair))
    short, refined = shortlist(keys, lambda ids: np.asarray(low)[ids])
    return {
        "key": sorted(a[:16]),
        "low": sorted(b[:16]),
        "blend": sorted(ordered(np.add(np.asarray(keys, dtype=float), low))[:16]),
        "alternate": sorted(alt[:16]),
        "short": short,
        "refined": refined,
        "low32": sorted(sorted(short, key=lambda i: -low[i])[:16]),
    }


def expected(hits):
    if not 0 <= hits <= 32:
        raise ValueError("invalid hit count")
    return 1 - comb(32 - hits, 16) / comb(32, 16)
