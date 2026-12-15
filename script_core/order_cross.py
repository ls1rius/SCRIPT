"""Intervene on list assignment and presentation order independently."""

from collections import Counter

import numpy as np

from script_core.capacity_curve import select


def presentations(key, n, times, sim, matched):
    chosen, other = select(key, n, times, sim)
    if set(matched) != set(chosen) or any(
        matched[i] != v["k192"] for i, v in chosen.items()
    ):
        raise ValueError("matched retrieval drift")
    if Counter(map(tuple, matched.values())) != Counter(
        tuple(v["rotated"]) for v in chosen.values()
    ):
        raise ValueError("not a balanced rotation")
    result = {}
    for uid, row in chosen.items():
        if other[uid] == uid:
            raise ValueError("self rotation")
        views = {}
        for arm, source in [("rotated", "rotated"), ("small", "k16")]:
            seq = row[source]
            views[arm] = seq
            views[arm + "_rev"] = seq[:1] + seq[-2:0:-1] + seq[-1:]
        result[uid] = {
            "presentation": views,
            "selections": {
                "high16": matched[uid],
                **{k: sorted(s) for k, s in views.items()},
            },
            "rotation": other[uid],
        }
    return result


def score(raw, letter):
    z = np.array(raw, float)
    if z.shape != (4,) or not np.isfinite(z).all():
        raise ValueError("invalid scores")
    i = "ABCD".index(letter)
    z -= z.max()
    return {
        "centered": float(z[i] - z.mean()),
        "logp": float(z[i] - np.log(np.exp(z).sum())),
        "pred": "ABCD"[np.argmax(z)],
        "ties": int((z == 0).sum()),
        "gap": float(-np.sort(z)[-2]),
    }


def video_interval(keys, delta):
    """Questions weighted equally, draw videos with replacement, including their sizes."""
    values = np.asarray(delta, float)
    if (
        len(keys) != len(values)
        or not len(keys)
        or values.ndim != 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("bad contrast")
    sums = {}
    for key, d in zip(keys, values):
        a, b = sums.get(key, (0, 0))
        sums[key] = a + d, b + 1
    x = np.array(list(sums.values()))
    draws = np.random.default_rng(1213).integers(len(x), size=(10000, len(x)))
    z = x[draws].sum(axis=1)
    return {
        "mean": float(values.mean()),
        "ci": np.quantile(z[:, 0] / z[:, 1], [0.025, 0.975]).tolist(),
        "videos": len(x),
        "per_video_sum": {k: float(t[0]) for k, t in sums.items()},
    }
