"""Exact conditional comparison for a nested store and a random shared ranking."""

from math import comb

import numpy as np


def miss(n, h, k):
    if not (0 <= h <= n and 0 <= k <= n):
        raise ValueError("invalid population")
    return comb(n - h, k) / comb(n, k)


def shared_random(old, new, h_old, h_new, k):
    """h_new counts hits among ADDED candidates only. Use the same random order.

    Given J old candidates in the combined top k, the first J old candidates
    are a prefix of the old top k. Both selections miss iff all k old positions
    miss and the top (k-J) new positions miss. Relative orders within each pool
    are independent of the pool membership sequence.
    """
    p = miss(old, h_old, k)
    q = miss(old + new, h_old + h_new, k)
    if not 0 <= h_new <= new:
        raise ValueError("invalid new hits")
    joint = 0.0
    for j in range(max(0, k - new), k + 1):
        w = comb(old, j) * comb(new, k - j) / comb(old + new, k)
        joint += w * p * miss(new, h_new, k - j)
    return {
        "both": 1 - p - q + joint,
        "old_only": q - joint,
        "large_only": p - joint,
        "neither": joint,
    }


def compare_order(scores, old, marked, k=16):
    n = len(scores)
    if not (
        len(set(old)) == len(old)
        and k <= len(old)
        and set(old) <= set(range(n))
        and set(marked) <= set(range(n))
        and np.isfinite(scores).all()
    ):
        raise ValueError("input")
    retained = set(old)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    sub = [i for i in order if i in retained]
    a = next((j + 1 for j, i in enumerate(sub) if i in marked), None)
    b = next((j + 1 for j, i in enumerate(order) if i in marked), None)
    before = a is not None and a <= k
    after = b is not None and b <= k
    result = {
        "old_rank": a,
        "large_rank": b,
        "class": {
            (True, True): "both",
            (True, False): "old_only",
            (False, True): "large_only",
            (False, False): "neither",
        }[before, after],
    }
    if before and not after:
        winner = sub[a - 1]
        high = [i for i in order[: order.index(winner)] if i not in retained]
        result.update(
            old_target=winner,
            added_above=len(high),
            added_tied=sum(bool(scores[j] == scores[winner]) for j in high),
            new_topk=sum(i not in retained for i in order[:k]),
            gap_to_cutoff=float(scores[order[k - 1]] - scores[winner]),
        )
        assert a + len(high) == order.index(winner) + 1
    return result
