"""Privileged deletion and location controls on a strict 192-slot cache."""

from collections import defaultdict

import numpy as np


def surround(times, bounds):
    lo, hi = bounds
    if len(times) != 192 or times != sorted(set(times)) or not 1 <= hi - lo <= 60:
        raise ValueError("invalid grid or window")
    mid = (lo + hi) / 2
    ranked = sorted(times, key=lambda t: (abs(t - mid), t))
    core = {t for t in times if lo <= t < hi}
    h = len(core)
    near = sorted(ranked[:16])
    if h > 8 or not core <= set(near):
        raise ValueError("cannot construct matched comparison")
    neighbors = [t for t in ranked[:16] if t not in core]
    extras = ranked[16 : 16 + h]
    context = sorted(neighbors + extras)
    matched = sorted(list(core) + neighbors[h:] + extras)
    start = times.index(near[0])
    shift = start - 88 if start >= 88 else start + 88
    far = times[shift : shift + 16]
    assert near == times[start : start + 16] and len(far) == 16
    assert len(set(context) & set(matched)) == 16 - h and not set(context) & core
    assert not set(far) & (set(near) | set(context) | set(matched))
    return {
        "near": near,
        "context": context,
        "matched": matched,
        "far": far,
        "far_true": far,
    }, h


def clock(q, arm):
    return q["selections"]["context" if arm == "far" else arm]


def adjusted(rows, a, b):
    cluster = defaultdict(lambda: [0, 0])
    for r in rows:
        v = cluster[r["key"]]
        v[0] += int(r["ok"][a]) - int(r["ok"][b])
        v[1] += 1
    if len(cluster) < 10:
        raise ValueError("too few videos")
    data = np.array(list(cluster.values()), dtype=np.int64)
    draws = np.random.default_rng(1213).integers(len(data), size=(10000, len(data)))
    totals = data[draws].sum(axis=1)
    return np.quantile(totals[:, 0] * 100 / totals[:, 1], [0.0125, 0.9875]).tolist()
