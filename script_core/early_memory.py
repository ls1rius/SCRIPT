"""Online image-slot costs of a chronological prefix of a larger spread grid.

Unknown stopping time, no reread. Each slot stores one entire frame. The
functions only use the observation count and indices, no pixels or questions.
"""

from script_core.online_retention import spread


def demand(n, slots=16, read=8):
    """Conditional future inclusion probability under P(T>=m)=1/m.

    Keys are exactly all indices already observed that some future read needs.
    For u>slots and integer s a power of two, spread(m,slots) equals
    s*spread(u,slots) on the whole block (s*(u-1), s*u]. Count each block
    once using u in (slots,2*slots], plus prefixes <= slots at s=1.
    """
    if n < 1 or not 1 <= read <= slots:
        raise ValueError("invalid prefix or budget")
    weights = {0: 1.0}
    scale = 1
    while scale < n:
        first = max(1 if scale == 1 else slots + 1, (n - 1) // scale + 1)
        for u in range(first, 2 * slots + 1):
            lo = max(n, (u - 1) * scale + 1)
            hi = u * scale
            mass = n * ((hi + 1 - lo) / lo) / (hi + 1)
            for j in spread(u, slots)[1:read]:
                i = j * scale
                if i >= n:
                    break
                weights[i] = weights.get(i, 0.0) + mass
        scale *= 2
    return weights


def peak(slots=16, read=8):
    """Exact maximum over all positive prefix lengths, not a simulation cap."""
    table = [len(demand(n, slots, read)) for n in range(1, 2 * slots + 1)]
    return max(table), table.index(max(table)) + 1


def advance(retained, n, slots=16, read=8):
    """Carry at most read frames. Greedy choice with no reread or lookahead."""
    if (
        len(retained) != min(n - 1, read)
        or any(not 0 <= i < n - 1 for i in retained)
        or len(set(retained)) != len(retained)
    ):
        raise ValueError("invalid previous memory")
    weights = demand(n, slots, read)
    order = sorted([*retained, n - 1], key=lambda i: (-weights.get(i, 0.0), i))
    return sorted(order[:read])
