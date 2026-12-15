"""Exact expected top-K hit transitions under nested uniform candidate expansion."""

from functools import lru_cache
from math import comb

import numpy as np


@lru_cache(maxsize=65536)
def weight(m, before, neg, take, optional):
    # Probability that this candidate is present and exactly take optional
    # negatives (no optional positives) precede it in the current subset.
    out = np.zeros(m + 1)
    left = take + optional
    remaining = m - before - optional
    count = comb(neg, take)
    for j in range(remaining + 1):
        out[j + left] = count * comb(remaining, j) / comb(m, j + left)
    out.flags.writeable = False
    return out


def curve(required, positive, limit=16):
    """Inputs are aligned in descending score order, deterministically tie-broken."""
    fixed = np.asarray(required, dtype=bool)
    good = np.asarray(positive, dtype=bool)
    if fixed.ndim != 1 or good.shape != fixed.shape or not 1 <= limit <= fixed.sum():
        raise ValueError("invalid ranks or cutoff")
    m = int((~fixed).sum())
    add, drop, direct = np.zeros((3, m + 1))
    anchors = before = neg = 0
    for hard, target in zip(fixed.tolist(), good.tolist(), strict=True):
        optional = int(not hard)
        # First available positive among the top K, counted independently.
        need = limit - 1 - anchors
        if target:
            for h in range(min(need, neg) + 1):
                direct += weight(m, before, neg, h, optional)
        # At the Kth selected item, all K-1 selected predecessors must be
        # negative to change status when a single candidate arrives.
        if need <= neg:
            if target and neg > need:
                drop += (neg - need) * weight(m, before, neg, need, optional)
            if not target and before > neg:
                add += (before - neg) * weight(m, before, neg, need, optional)
        if hard:
            anchors += 1
            if target or anchors == limit:
                break
        else:
            before += 1
            neg += int(not target)
    remain = np.arange(m, 0, -1)
    gain = add[:-1] / remain
    loss = drop[:-1] / remain
    if not np.allclose(np.diff(direct), gain - loss, rtol=0, atol=1e-11):
        raise ArithmeticError("positive-rank and marginal counts differ")
    if not (
        np.all(direct <= 1 + 1e-11)
        and np.all(gain <= 1 - direct[:-1] + 1e-11)
        and np.all(loss <= direct[:-1] + 1e-11)
    ):
        raise ArithmeticError("invalid probability")
    return direct, gain, loss
