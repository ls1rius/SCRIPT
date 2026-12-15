"""Counterfactual readouts from the union of two nested memory selections."""

import itertools
import math


def distance(a, b):
    return sum(abs(i - j) for i, j in zip(a, b, strict=True))


def replace(base, old, new):
    if not set(old) <= set(base) or set(base) & set(new) or len(old) != len(new):
        raise ValueError("invalid symmetric exchange")
    return sorted((set(base) - set(old)) | set(new))


def places(seq, items):
    return [seq.index(t) for t in items]


def exchange(small, large, bounds):
    for x in (small, large):
        if len(x) != 16 or list(x) != sorted(set(x)) or not all(map(math.isfinite, x)):
            raise ValueError("require 16 distinct sorted image times")
    if not bounds:
        return None
    a, b = bounds
    if not a < b:
        raise ValueError("invalid interval")
    inside = [[t for t in x if a <= t < b] for x in (small, large)]
    if bool(inside[0]) == bool(inside[1]):
        return None
    gain = bool(inside[1])
    h, m = (large, small) if gain else (small, large)
    target = inside[int(gain)]
    k = len(target)
    eligible = sorted(set(h) - set(m) - set(target))
    if len(eligible) < k:
        raise ValueError("insufficient disjoint controls")

    # Use integer milliseconds to avoid floating point tie-breaking.
    def cost(c):
        return distance(
            [round(1000 * t) for t in c], [round(1000 * t) for t in target]
        ), c

    c = min(itertools.combinations(sorted(set(m) - set(h)), k), key=cost)
    mt = replace(m, c, target)
    hc = replace(h, target, c)

    def objective(p):
        mp = replace(m, c, p)
        hp = replace(h, p, c)
        shift = distance(places(mt, target), places(mp, p)) + distance(
            places(hp, target), places(hc, p)
        )
        return shift, distance(places(h, target), places(h, p)), p

    p = min(itertools.combinations(eligible, k), key=objective)
    views = {"mt": mt, "mp": replace(m, c, p), "ht": replace(h, p, c), "hp": hc}
    assert all(len(v) == 16 and set(v) <= set(h) | set(m) for v in views.values())
    for prefix in ("m", "h"):
        l, r = views[prefix + "t"], views[prefix + "p"]
        assert set(l) - set(r) == set(target) and set(r) - set(l) == set(p)
    return {
        "gain": gain,
        "t": target,
        "c": list(c),
        "p": list(p),
        "shift": objective(p)[0],
        "distance_ms": cost(c)[0],
        "views": views,
    }


def effects(hit, miss, mt, mp, ht, hp):
    """Unscaled by migration sign. All results use the original units."""
    target = (mt - miss + hit - hp) / 2
    placebo = (mp - miss + hit - ht) / 2
    return {
        "specific": target - placebo,
        "target": target,
        "placebo": placebo,
        "rest": hit - miss - target,
        "total": hit - miss,
        "miss_background": mt - mp,
        "hit_background": ht - hp,
    }
