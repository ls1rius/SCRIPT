"""Partial recency allocation with a protected semantic prefix."""

from script_core.local_read import select


def mixed(times, scores):
    select(
        times, scores
    )  # Validate the 192-slot W32 bank, including dense-tail geometry.
    order = sorted(range(192), key=lambda i: (-scores[i], i))
    indices = set(order[:8])
    for start in range(160, 192, 4):
        for offset in (1, 2, 0, 3):
            if start + offset not in indices:
                indices.add(start + offset)
                break
    for i in order:
        if len(indices) == 16:
            break
        if i >= 160:
            indices.add(i)
    return [times[i] for i in sorted(indices)]
