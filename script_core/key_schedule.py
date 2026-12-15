"""Schedule persistent CLIP keys without future arrivals or query information."""

from script_core.nested_memory import rank
from script_core.online_retention import spread


def choose(pending, limit, batch, policy):
    """Called after any JPEG eviction and admission, before the next query."""
    if not 1 <= batch <= limit + 1 or len(pending) > limit + 1:
        raise ValueError("invalid pending state")
    if policy not in ("durable", "old", "recent", "fragile"):
        raise ValueError(policy)
    if len(pending) <= limit:
        return []
    key = rank if policy in ("durable", "fragile") else int
    return sorted(pending, key=key, reverse=policy in ("recent", "fragile"))[:batch]


def arrivals(horizon, capacity):
    """Return the deterministic *accepted* events only, checking every prefix."""
    before = set()
    for n in range(1, horizon + 1):
        after = set(spread(n, capacity))
        if after != before:
            assert after - before == {n - 1}
            removed = before - after
            assert len(removed) <= 1
            if removed:
                assert max(removed, key=rank) == max(before, key=rank)
            yield n, next(iter(removed), None)
            before = after


def simulate(events, capacity, limit, batch, policy):
    if not 0 <= limit < capacity:
        raise ValueError("invalid capacity")
    missing = set()
    total = 0
    peak = 0
    for n, removed in events:
        missing.discard(removed)
        missing.add(n - 1)
        ids = choose(missing, limit, batch, policy)
        total += len(ids)
        missing.difference_update(ids)
        assert len(missing) <= limit
        keys = min(n, capacity) - len(missing)
        peak = max(peak, keys)
        assert peak <= capacity - limit - 1 + batch
        yield n, total, len(missing), peak
