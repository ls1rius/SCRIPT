"""Ranked retrieval with non-maximum suppression on true or permuted slot positions."""

import hashlib
import math


def permutation(key):
    return sorted(
        range(192),
        key=lambda i: hashlib.sha256(f"lv-nms-1213/{key}/{i}".encode()).digest(),
    )


def suppress(values, positions, radius=2):
    if (
        len(values) != 192
        or not all(map(math.isfinite, values))
        or sorted(positions) != list(range(192))
    ):
        raise ValueError("bad retrieval inputs")
    chosen = []
    for i in sorted(range(192), key=lambda i: (-values[i], i)):
        if all(abs(positions[i] - positions[k]) > radius for k in chosen):
            chosen.append(i)
        if len(chosen) == 16:
            return sorted(chosen)
    raise ValueError("insufficient positions")
