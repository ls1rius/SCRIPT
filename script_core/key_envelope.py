"""Exact intervals between two full key write-backs on the dyadic grid."""

from script_core.key_schedule import arrivals
from script_core.nested_memory import rank


def terminal_start(k, limit, gap):
    """Later arrivals can only enter on multiples of step; none can trigger work."""
    if min(k, limit, gap) < 1:
        raise ValueError("positive grid, buffer and gap required")
    step = 1
    while step * limit < gap:
        step *= 2
    return step * k


def intervals(k, batch, limit, gap):
    """Nonconstant intervals suffice: first query last before a change, second at a change.

    Return (start, end, proactive, query, on_demand, wasted) in image units.
    Full keys fit, no key-only evictions. Start after a full write-back, at >= k.
    """
    if not batch - 1 <= limit <= k or batch < 1:
        raise ValueError("invalid batch or allowance")
    stop = terminal_start(k, limit, gap)
    if stop == k:
        return
    events = [(n, e) for n, e in arrivals(stop + gap, k) if n > k]
    priority = {n - 1: rank(n - 1) for n, _ in events}

    def pad(n):
        return ((n + batch - 1) // batch) * batch

    for i, (t, _) in enumerate(events):
        start = t - 1
        if start >= stop:
            break
        missing = set()
        live = set()
        writes = 0
        for j in range(i, len(events)):
            end, evicted = events[j]
            if end > start + gap:
                break
            live.discard(evicted)
            missing.discard(evicted)
            live.add(end - 1)
            missing.add(end - 1)
            if len(missing) > limit:
                take = sorted(missing, key=priority.__getitem__)[:batch]
                missing.difference_update(take)
                writes += batch
            if writes:
                wasted = writes + len(missing) - len(live)
                yield start, end, writes, pad(len(missing)), pad(len(live)), wasted


def audit(k, batch, limit, gap):
    worst = None
    first = None
    max_waste = None
    count = bad = 0
    for a, b, w, q, base, lost in intervals(k, batch, limit, gap):
        count += 1
        diff = w + q - base
        assert (
            diff >= 0 and diff % batch == 0 and 0 <= lost and abs(lost - diff) < batch
        )
        item = {
            "start": a,
            "end": b,
            "gap": b - a,
            "writes": w,
            "query": q,
            "demand": base,
            "extra": diff,
            "waste": lost,
        }
        if max_waste is None or lost > max_waste["waste"]:
            max_waste = item
        if diff > 0:
            bad += 1
            if not first or b - a < first["gap"]:
                first = item
            if not worst or diff > worst["extra"]:
                worst = item
    return {
        "limit": limit,
        "gap_bound": gap,
        "terminal_start": terminal_start(k, limit, gap),
        "compressed_intervals_with_work": count,
        "more_expensive": bad,
        "first_failure": first,
        "worst": worst,
        "max_wasted": max_waste,
    }
