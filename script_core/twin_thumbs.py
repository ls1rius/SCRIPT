"""Small P plus 32 historical thumbnail slots and a four-arrival pending window."""

import struct
from collections import Counter
from script_core.twin_small import Small, SIZE as CORE, CAP, slot, INFO, WIDTH

ARMS = tuple(x + y for x in "FAN" for y in "TV")
COUNT = 32
BLOCK = 4
HEAD = struct.Struct("<2sQ")
IDX = struct.Struct("<Q")
IMAGE = 56 * 32 * 3 // 2
STRIDE = IMAGE + IDX.size
SIZE = CORE + HEAD.size + (COUNT + BLOCK) * STRIDE
assert SIZE <= 512 * 1024


class Thumbs:
    __slots__ = ("core", "extra")

    def __init__(self, source, arm, book, model):
        if arm not in ARMS:
            raise ValueError("policy")
        self.core = Small(source, "P", 4, book, model)
        self.extra = bytearray(SIZE - CORE)
        HEAD.pack_into(self.extra, 0, arm.encode(), 0)

    def encode(self):
        return bytes(self.core.data) + bytes(self.extra)

    @property
    def header(self):
        arm, g = HEAD.unpack_from(self.extra)
        return arm.decode(), g

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.core = Small.restore(b[:CORE])
        obj.extra = bytearray(b[CORE:])
        arm, g = obj.header
        _, _, mode, step, closed, n, _, _ = obj.core.header
        if arm not in ARMS or mode != b"P" or step != 4 or g != (n + 3 * closed) // 4:
            raise ValueError("header")
        ids = [obj.ordinal(j) for j in range(min(g, COUNT))]
        if len(set(i // 4 for i in ids)) != len(ids) or any(
            i >= min(n, 4 * g) for i in ids
        ):
            raise ValueError("ordinal")
        for j in range(BLOCK):
            if 4 * g + j < n:
                if obj.ordinal(COUNT + j) != 4 * g + j:
                    raise ValueError("pending")
            elif any(obj.buf(COUNT + j)):
                raise ValueError("unused")
        return obj

    def buf(self, j):
        off = HEAD.size + j * STRIDE
        return memoryview(self.extra)[off : off + STRIDE]

    def ordinal(self, j):
        return IDX.unpack_from(self.buf(j))[0]

    def commit(self):
        arm, g = self.header
        n = self.core.header[5]
        ids = list(range(g * BLOCK, n))
        assert 1 <= len(ids) <= BLOCK
        winner = ids[0]
        if arm[0] == "A":
            winner = next((i for i in ids if self.core.at(i)[3] == 1), winner)
        elif arm[0] == "N":
            winner = max(ids, key=lambda i: self.core.at(i)[1])
        dest = g
        if g >= COUNT:
            sites = sorted((self.ordinal(j), j) for j in range(COUNT))
            blocks = [0] + [i // 4 for i, j in sites] + [g]

            def version(i):
                if i < n - CAP:
                    return -1
                return i - self.core.at(i)[3] + 1

            versions = (
                [version(i) for i, j in sites] + [version(winner)]
                if arm[1] == "V"
                else [0] * (COUNT + 1)
            )
            freq = Counter(versions)

            def cost(k):
                gap = (blocks[k + 1] - blocks[k]) * (blocks[k + 2] - blocks[k + 1])
                return (
                    versions[k] != -1 and freq[versions[k]] == 1,
                    gap,
                    -blocks[k + 1],
                )

            dest = sites[min(range(COUNT), key=cost)][1]
        self.buf(dest)[:] = self.buf(COUNT + winner % 4)
        self.extra[HEAD.size + COUNT * STRIDE :] = bytes(BLOCK * STRIDE)
        HEAD.pack_into(self.extra, 0, arm.encode(), g + 1)

    def push(self, t, image, key, label, thumb):
        if len(thumb) != IMAGE:
            raise ValueError("thumbnail")
        n = self.core.header[5]
        self.core.push(t, image, key, label)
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
        if not self.core.header[4]:
            raise ValueError("not sealed")
        v = self.core.version(i)
        i = v["ordinal"]
        begin = max(0, self.core.header[5] - CAP, i - self.core.at(i)[3] + 1)
        ids = [(self.core.info(j)[0], j) for j in self.core.slots()]
        full = [(k, j) for k, j in ids if begin <= k <= i]
        if full:
            k, j = max(full)
            data = bytes(self.core.data[slot(j) + INFO.size : slot(j) + WIDTH])
            kind = "full"
        else:
            small = [(self.ordinal(j), j) for j in range(min(COUNT, self.header[1]))]
            k, j = max(
                ((k, j) for k, j in small if begin <= k <= i), default=(None, None)
            )
            data = bytes(self.buf(j)[IDX.size :]) if j is not None else None
            kind = "thumbnail" if data else "unavailable"
        return (
            dict(
                version=v,
                kind=kind,
                evidence=k,
                time=self.core.at(k)[0] if k is not None else None,
            ),
            data,
        )
