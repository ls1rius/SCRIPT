"""Replay four-arrival windows into 380 thumbnails with matched update counts."""

import struct, numpy as np
from script_core.lv_mini import (
    Mini,
    LOG,
    META,
    STRIDE,
    ROOM,
    SIZE,
    HEAD,
    HEADER,
    PACKED,
    pos,
    classify,
    update,
)
from script_core.lv_local import CAP, BASE

ARMS = ("FT", "AT", "NT", "AV", "AE", "AW")
LIVE = 380
BLOCK = 4


def choose_victim(sites, new, policy, runs, first):
    # Absolute starts of runs in the live ring, with first retained row as left boundary.
    order = np.argsort(sites)
    ids = np.r_[sites[order], new].astype(np.int64)
    blocks = ids // 4
    gaps = np.diff(np.r_[0, blocks])
    products = gaps[:-1] * gaps[1:]
    if policy == "T":
        return int(order[len(order) - 1 - np.argmin(products[::-1])])
    versions = np.searchsorted(runs, ids, side="right") - 1
    prev = np.r_[False, versions[:-2] == versions[1:-1]]
    following = versions[:-1] == versions[1:]
    if policy == "V":
        cost = (~prev & ~following).astype(int)
    elif policy == "E":
        cost = np.where(prev, 0, np.where(following, 1, 2))
    elif policy == "W":
        ends = runs[np.minimum(versions[:-1] + 1, len(runs) - 1)]
        cost = np.where(prev, 0, np.minimum(ends, ids[1:]) - ids[:-1])
    else:
        raise ValueError("policy")
    cost[ids[:-1] < first] = -1
    return int(order[np.lexsort((-blocks[:-1], products, cost))[0]])


class AsOf(Mini):
    __slots__ = ()

    def __init__(self, k, book, arm):
        if arm not in ARMS:
            raise ValueError("arm")
        super().__init__(k, book)
        self.log[:4] = b"AS" + arm.encode()

    def sites(self):
        return np.ndarray(
            (min(LIVE, self.info[1]),), "<u4", self.images, META.size, (STRIDE,)
        ).astype(np.int64)

    def locate(self, i):
        hit = np.flatnonzero(self.sites() == i)
        return int(hit[0]) if len(hit) else None

    def runs(self):
        n = self.header[2]
        first = max(n - CAP, 0)
        raw = np.ndarray((CAP,), np.uint8, self.log, BASE + 7, (PACKED.size,))
        vals = (raw[:n] if n <= CAP else np.roll(raw, -first % CAP)) >> 4
        return np.r_[first, first + 1 + np.flatnonzero(vals[:-1] != vals[1:]), n]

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
            j = choose_victim(
                self.sites(),
                i,
                arm[1],
                self.runs() if arm[1] != "T" else None,
                max(0, n - CAP),
            )
        self.slot(j)[:] = self.slot(LIVE + i % 4)
        self.images[META.size + LIVE * STRIDE :] = bytes(BLOCK * STRIDE)
        META.pack_into(self.images, 0, False, g + 1)

    def push(self, image, key, matrix):
        magic, src, n, prior = self.header
        if (
            self.info[0]
            or n >= 2**32
            or len(image) != ROOM
            or key.shape != (768,)
            or key.dtype != np.int8
        ):
            raise ValueError("input")
        ms = HEADER.unpack_from(image)[0]
        previous = self.at(n - 1) if n else None
        if n and ms <= previous[0]:
            raise ValueError("time")
        code = np.packbits(key >= 0).tobytes()
        jump = (
            (int.from_bytes(code, "big") ^ int.from_bytes(prior, "big")).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(previous, raw, jump)
        self.slot(LIVE + n % 4)[:] = struct.pack("<I", n) + image + key.tobytes()
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(a << 4) | b for a, b in zip(raw, state)],
            jump,
            reset
        )
        HEAD.pack_into(self.log, 0, magic, src, n + 1, code)
        if n % 4 == 3:
            self.commit()

    def close(self):
        if self.info[0]:
            raise ValueError("closed")
        if self.header[2] % 4:
            self.commit()
        super().close()

    def evidence_at(self, i):
        self.at(i)
        runs = self.runs()
        lo = int(runs[np.searchsorted(runs, i, side="right") - 1])
        ids = self.sites()
        hit = ids[(ids >= lo) & (ids <= i)]
        if not len(hit):
            return None
        k = int(hit.max())
        return k, self.evidence(k)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, _ = obj.header
        closed, g = obj.info
        if (
            magic[:2] != b"AS"
            or magic[2:].decode() not in ARMS
            or g != (n + 3 * closed) // 4
        ):
            raise ValueError("header")
        ids = obj.sites()
        if len(np.unique(ids // 4)) != len(ids) or np.any(ids >= min(4 * g, n)):
            raise ValueError("slots")
        for j in range(4):
            if g * 4 + j < n:
                if obj.ordinal(LIVE + j) != 4 * g + j:
                    raise ValueError("pending")
            elif any(obj.slot(LIVE + j)):
                raise ValueError("scratch")
        return obj
