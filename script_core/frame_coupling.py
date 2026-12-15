"""Equal frame-by-position probabilities with controlled adjacent sampling gaps."""

from collections import defaultdict

import numpy as np


def thumbnails(images):
    a = np.asarray(images)
    if a.ndim != 4 or a.dtype != np.uint8 or a.shape[1:] != (196, 336, 3):
        raise ValueError("expected RGB frames")
    return (
        a.reshape(len(a), 14, 14, 24, 14, 3)
        .sum((2, 4), dtype=np.int64)
        .reshape(len(a), -1)
    )


def paths(n, swaps):
    bits = [0]
    for j in range(n - 1):
        bits.append(bits[-1] ^ int(j in swaps))
    return [[2 * j + (b ^ phase) for j, b in enumerate(bits)] for phase in (0, 1)]


def coupling(images, ordinals):
    a = thumbnails(images)
    if (
        len(a) < 4
        or len(a) % 2
        or sorted(set(ordinals)) != list(ordinals)
        or len(ordinals) != len(a)
    ):
        raise ValueError("expected even number of sorted samples")
    n = len(a) // 2
    groups = defaultdict(list)
    costs = []
    for j in range(n - 1):
        start = 2 * j
        group = tuple(int(v) for v in np.diff(ordinals[start : start + 4]))
        groups[group].append(j)
        x, y, z, w = a[start : start + 4]
        # (x-w)^2+(y-z)^2-(x-z)^2-(y-w)^2
        costs.append(int(2 * ((x - y) @ (z - w))))
    result = {}
    for tag, sign in [("C", 1), ("D", -1)]:
        chosen = set()
        for indices in groups.values():
            chosen.update(
                sorted(indices, key=lambda j: (sign * costs[j], j))[: len(indices) // 2]
            )
        for i, path in enumerate(paths(n, chosen)):
            result[tag + str(i)] = path
    return result
