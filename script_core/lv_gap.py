"""Constrain loss-minimizing eviction by a growing block-gap limit."""

import numpy as np
from script_core.lv_asof import AsOf, LIVE, BLOCK, CAP, META, STRIDE, Mini

ARMS = ("FG", "AG", "NG")


def victim(sites, new, runs, first):
    order = np.argsort(sites)
    ids = np.r_[sites[order], new].astype(np.int64)
    blocks = ids // BLOCK
    gaps = np.diff(np.r_[0, blocks])
    limit = 2 * blocks[-1] // len(sites)
    eligible = np.flatnonzero(gaps[1:] + gaps[:-1] <= limit)
    assert len(eligible)
    positions = np.searchsorted(runs, ids, side="right") - 1
    ends = runs[positions[:-1] + 1]
    loss = np.minimum(ends, ids[1:]) - ids[:-1]
    loss[1:][positions[1:-1] == positions[:-2]] = 0
    loss[ids[:-1] < first] = -1
    product = gaps[:-1] * gaps[1:]
    best = eligible[
        np.lexsort((-blocks[eligible], product[eligible], loss[eligible]))[0]
    ]
    return int(order[best])


class Gap(AsOf):
    __slots__ = ()

    def __init__(self, k, book, arm):
        if arm not in ARMS:
            raise ValueError("policy")
        Mini.__init__(self, k, book)
        self.log[:4] = b"AG" + arm.encode()

    @classmethod
    def restore(cls, b):
        if b[:2] != b"AG" or b[2:4].decode() not in ARMS:
            raise ValueError("policy")
        obj = super().restore(b"ASAT" + b[4:])
        obj.log[:4] = b[:4]
        return obj

    def commit(self):
        arm = self.header[0][2:].decode()
        n = self.header[2]
        g = self.info[1]
        lo = 4 * g
        ids = range(lo, n)
        assert 1 <= n - lo <= 4
        i = lo
        if arm[0] == "A":
            i = next(
                (t for t in ids if t == 0 or self.at(t)[4] != self.at(t - 1)[4]), lo
            )
        elif arm[0] == "N":
            i = max(ids, key=lambda t: self.at(t)[11])
        j = g
        if g >= LIVE:
            j = victim(self.sites(), i, self.runs(), max(0, n - CAP))
        self.slot(j)[:] = self.slot(LIVE + i % 4)
        self.images[META.size + LIVE * STRIDE :] = bytes(BLOCK * STRIDE)
        META.pack_into(self.images, 0, False, g + 1)

        if g >= LIVE:
            assert np.diff(np.r_[0, np.sort(self.sites() // 4)]).max() <= 2 * g // LIVE
