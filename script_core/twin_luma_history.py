"""A bounded visual history, without a learned writer or model key."""

import struct
from script_core.twin_luma_small import Luma, SIZE as CORE, CAP, slot, INFO
from script_core.twin_thumbs import IDX, IMAGE, STRIDE

HEAD = struct.Struct("<2sQ")
COUNT = 69
BLOCK = 4
SIZE = CORE + HEAD.size + (COUNT + BLOCK) * STRIDE
ARMS = tuple(a + b for a in "FBN" for b in "TW")
assert SIZE <= 512 * 1024 < SIZE + STRIDE


class History:
    __slots__ = ("core", "extra")

    def __init__(self, source, arm):
        if arm not in ARMS:
            raise ValueError("arm")
        self.core = Luma(source, 4, 0)
        self.extra = bytearray(SIZE - CORE)
        HEAD.pack_into(self.extra, 0, arm.encode(), 0)

    @property
    def header(self):
        a, g = HEAD.unpack_from(self.extra)
        return a.decode(), g

    def encode(self):
        return bytes(self.core.data) + bytes(self.extra)

    def buf(self, j):
        p = HEAD.size + j * STRIDE
        return memoryview(self.extra)[p : p + STRIDE]

    def index(self, j):
        return IDX.unpack_from(self.buf(j))[0]

    def sites(self):
        return [self.index(j) for j in range(min(COUNT, self.header[1]))]

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        s = cls.__new__(cls)
        s.core = Luma.restore(b[:CORE])
        s.extra = bytearray(b[CORE:])
        arm, g = s.header
        _, _, hz, phase, closed, n, _ = s.core.header
        if arm not in ARMS or hz != 4 or phase or g != (n + 3 * closed) // 4:
            raise ValueError("header")
        ids = s.sites()
        if len(set(i // 4 for i in ids)) != len(ids) or any(
            i >= min(n, g * 4) for i in ids
        ):
            raise ValueError("thumbnail")
        for i in range(g * 4, n):
            if s.index(COUNT + i % 4) != i:
                raise ValueError("pending")
        if closed and any(s.extra[HEAD.size + COUNT * STRIDE :]):
            raise ValueError("scratch")
        return s

    def commit(self):
        a, g = self.header
        n = self.core.header[5]
        lo = g * 4
        assert lo < n <= lo + 4
        winner = lo
        if a[0] == "B":
            winner = next((i for i in range(lo, n) if self.core.at(i)[3] == 1), lo)
        if a[0] == "N":
            winner = max(range(lo, n), key=lambda i: self.core.at(i)[1])
        dest = g
        if g >= COUNT:
            old = sorted((i, j) for j, i in enumerate(self.sites()))
            sites = [i for i, j in old] + [winner]

            def loss(k):
                i = sites[k]
                left = sites[k - 1] // 4 if k else 0
                right = sites[k + 1]
                gap = (i // 4 - left) * (right // 4 - i // 4)
                cost = 0
                if a[1] == "W" and i >= n - CAP:
                    first = i - self.core.at(i)[3] + 1
                    if k == 0 or sites[k - 1] < max(n - CAP, first):
                        cost = (
                            next(
                                (
                                    v
                                    for v in range(i + 1, right)
                                    if self.core.at(v)[3] == 1
                                ),
                                right,
                            )
                            - i
                        )
                return cost, gap, -i

            dest = old[min(range(COUNT), key=loss)][1]
        self.buf(dest)[:] = self.buf(COUNT + winner % 4)
        self.extra[HEAD.size + COUNT * STRIDE :] = bytes(4 * STRIDE)
        HEAD.pack_into(self.extra, 0, a.encode(), g + 1)

    def push(self, t, image, thumb):
        if len(thumb) != IMAGE:
            raise ValueError("thumbnail")
        n = self.core.header[5]
        self.core.push(t, image)
        b = self.buf(COUNT + n % 4)
        IDX.pack_into(b, 0, n)
        b[IDX.size :] = thumb
        if n % 4 == 3:
            self.commit()

    def close(self):
        if self.core.header[4]:
            raise ValueError("closed")
        if self.core.header[5] % 4:
            self.commit()
        self.core.close()

    def query(self, i=None):
        v = self.core.version(i)
        j = v["ordinal"]
        left = max(self.core.header[5] - CAP, j - self.core.at(j)[3] + 1)
        candidates = [(k, 0, p) for p, k in enumerate(self.sites()) if left <= k <= j]
        candidates.extend(
            (k, 1, p)
            for p, (k, _, _) in enumerate(self.core.winners())
            if left <= k <= j
        )
        if not candidates:
            return v, None, None
        k, full, p = max(candidates)
        b = (
            self.core.data[slot(p) + INFO.size : slot(p + 1)]
            if full
            else self.buf(p)[IDX.size :]
        )
        return v, k, bytes(b)
