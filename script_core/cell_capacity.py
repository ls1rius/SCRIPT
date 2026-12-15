"""Temporal voting cells on a nested 64-of-192 subset, without looking at QA labels."""

from collections import Counter

import numpy as np

from script_core.capacity_curve import select, subgrids


def cells(times, anchors):
    if (
        len(times) != 192
        or len(anchors) != 64
        or list(times) != sorted(set(times))
        or list(anchors) != sorted(set(anchors))
        or not 0 <= anchors[0] <= anchors[-1] < 192
        or not np.isfinite(times).all()
    ):
        raise ValueError("bad grid")
    ms = np.rint(np.asarray(times) * 1000).astype(np.int64)
    if not np.all(np.diff(ms) > 0) or not np.allclose(
        ms / 1000, times, atol=1e-8, rtol=0
    ):
        raise ValueError("timestamps must be distinct millisecond ticks")
    # Integer distances preserve exact midpoint ties, even on noninteger seconds.
    owners = np.argmin(np.abs(ms[:, None] - ms[list(anchors)]), axis=1)
    return {a: np.flatnonzero(owners == j).tolist() for j, a in enumerate(anchors)}


def best(groups, scores):
    if np.shape(scores) != (192,) or not np.isfinite(scores).all():
        raise ValueError("bad retrieval")
    winners = {
        a: min(indices, key=lambda i: (-scores[i], i)) for a, indices in groups.items()
    }
    top = sorted(winners, key=lambda a: (-scores[winners[a]], winners[a]))[:16]
    return {a: winners[a] for a in sorted(top)}


def views(key, n, times, archive):
    baseline, donor = select(key, n, times, archive)
    anchors = subgrids(n)["k64"]
    groups = cells(times, anchors)
    out = {}
    for u, z in zip(archive["uids"], archive["scores"], strict=True):
        win = best(groups, z)
        row = {a: baseline[u][a] for a in ("k16", "k64", "k192", "rotated")}
        row.update(
            rotated64=baseline[donor[u]]["k64"].copy(),
            proxy=[times[a] for a in win],
            winner=[times[i] for i in win.values()],
        )
        assert u != donor[u] and all(
            len(v) == 16 and sorted(set(v)) == v for v in row.values()
        )
        out[u] = row
    for orig, rot in [("k64", "rotated64"), ("k192", "rotated")]:
        assert Counter(tuple(v[orig]) for v in out.values()) == Counter(
            tuple(v[rot]) for v in out.values()
        )
    return out, donor
