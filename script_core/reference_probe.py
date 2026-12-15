"""Privileged one-frame substitution, evaluated separately from online policies."""

from bisect import bisect_left
from math import isfinite

from script_core.capacity_curve import subgrids


def selections(n, times, scores, bounds):
    if (
        len(times) != 192
        or len(scores) != 192
        or sorted(set(times)) != times
        or not all(map(isfinite, scores))
    ):
        raise ValueError("invalid candidates")
    lo, hi = bounds
    if not (0 < hi - lo <= 60):
        raise ValueError("expected short nonempty interval")
    grid = subgrids(n)
    order = sorted(range(192), key=lambda i: (-scores[i], i))
    pool64 = set(grid["k64"])
    old = [i for i in order if i in pool64][:16]
    current = order[:16]
    hits = {i for i, t in enumerate(times) if lo <= t < hi}
    old_hits = [i for i in old if i in hits]
    new_hits = [i for i in current if i in hits]
    sites = {"k16": grid["k16"], "k64": sorted(old), "k192": sorted(current)}
    info = {
        "stored_old": bool(pool64 & hits),
        "stored_large": bool(hits),
        "read_old": bool(old_hits),
        "read_large": bool(new_hits),
    }
    if hits and not new_hits:
        target = old_hits[0] if old_hits else next(i for i in order if i in hits)
        kept = sorted(current[:15])
        position = bisect_left(kept, target)

        def gap(i):
            return max(lo - times[i], times[i] - hi, 0.0)

        def key(i):
            return (
                bisect_left(kept, i) != position,
                gap(i) < 30,
                abs(scores[i] - scores[target]),
                times[i],
            )

        alternatives = [i for i in order[16:] if i not in hits]
        if not alternatives:
            raise ValueError("no control outside top16")
        control = min(alternatives, key=key)
        same_slot = bisect_left(kept, control) == position
        sites["restored"] = sorted([*kept, target])
        sites["control"] = sorted([*kept, control])
        if same_slot:
            sites["fixed_clock"] = sites["control"].copy()
        info.update(
            target=times[target],
            control=times[control],
            removed=times[current[-1]],
            same_slot=same_slot,
            rank=order.index(target) + 1,
            control_rank=order.index(control) + 1,
            score_gap=abs(float(scores[control]) - float(scores[target])),
            control_distance=gap(control),
        )
    return {a: [times[i] for i in ids] for a, ids in sites.items()}, info


def clock(q, arm):
    return q["selections"]["restored" if arm == "fixed_clock" else arm]
