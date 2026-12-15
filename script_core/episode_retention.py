"""Causal equal allocation among observed episodes for bounded streams."""

from script_core.online_retention import spread


def episode_sites(sizes, capacity):
    """Global indices from chronological length counters, with no horizon input.
    Include only episodes already started. For a fixed episode index i,
    its quota is nonincreasing as more episodes start, including m>K.
    """
    if not sizes or any(n < 1 for n in sizes) or capacity < 1:
        raise ValueError("invalid stream")
    base, rest = divmod(capacity, len(sizes))
    retained = []
    offset = 0
    for i, n in enumerate(sizes):
        k = base + (i < rest)
        if k:
            retained.extend(offset + j for j in spread(n, k))
        offset += n
    return retained


def slots(sizes, capacity=192):
    total = sum(sizes)
    complete, remainder = divmod(total, 40 * 4)
    regular = [160] * complete + ([remainder] if remainder else [])
    return {
        "spread": spread(total, capacity),
        "regular40": episode_sites(regular, capacity),
        "episode": episode_sites(sizes, capacity),
    }
