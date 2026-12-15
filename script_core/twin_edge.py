"""Bounded edge records. Inputs are one I420 image and a synchronous sign key."""

import struct, math
from script_core.twin_pool import YUV

ARMS = ("P", "D", "F")
HEAD = struct.Struct(
    "<c?QQQQ96s"
)  # policy, sealed, arrivals, groups, accepted, candidate copies, latest key
INFO = struct.Struct(
    "<QdHQ"
)  # retained ordinal, timestamp, jump size, transition source
WIDTH = INFO.size + YUV
SIZE = HEAD.size + 10 * WIDTH
assert SIZE <= 2**20


def start(i):
    return HEAD.size + i * WIDTH


class Edge:
    __slots__ = ("data",)

    def __init__(self, policy):
        if policy not in ARMS:
            raise ValueError("policy")
        self.data = bytearray(SIZE)
        HEAD.pack_into(self.data, 0, policy.encode(), False, 0, 0, 0, 0, b"")

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.data = bytearray(buf)
        policy, closed, n, g, a, c, _ = obj.header
        if (
            policy.decode() not in ARMS
            or g != ((max(n - 1, 0) + (3 if closed else 0)) // 4)
            or not min(8, g) <= a <= g
            or not g <= c <= n
        ):
            raise ValueError("header")
        return obj

    @property
    def header(self):
        return HEAD.unpack_from(self.data)

    def info(self, j):
        return INFO.unpack_from(self.data, start(j))

    def _commit(self, g):
        def rank(j):
            _, _, score, i = self.info(j)
            return score, -i

        dest = g if g < 8 else min(range(8), key=rank)
        if g >= 8 and rank(8) <= rank(dest):
            return 0
        self.data[start(dest) : start(dest + 1)] = memoryview(self.data)[
            start(8) : start(9)
        ]
        return 1

    def push(self, t, pixels, key):
        p, sealed, n, g, a, c, old = self.header
        if (
            sealed
            or len(key) != 96
            or len(pixels) != YUV
            or not math.isfinite(t)
            or t < 0
        ):
            raise ValueError("frame")
        if n:
            last = self.info(9)[1]
            if last >= t:
                raise ValueError("time")
            jump = (
                int.from_bytes(old, "little") ^ int.from_bytes(key, "little")
            ).bit_count()
            first = n % 4 == 1
            if first or jump > self.info(8)[2]:
                if first or p != b"F":
                    c += 1
                    if p == b"D":
                        i, ts = n, t
                        image = pixels
                    else:
                        i, ts = n - 1, last
                        image = memoryview(self.data)[start(9) + INFO.size :]
                    self.data[start(8) + INFO.size : start(9)] = image
                else:
                    i, ts = self.info(8)[:2]
                INFO.pack_into(self.data, start(8), i, ts, jump, n - 1)
            if n % 4 == 0:
                a += self._commit(g)
                g += 1
        INFO.pack_into(self.data, start(9), n, t, 0, n)
        self.data[start(9) + INFO.size :] = pixels
        HEAD.pack_into(self.data, 0, p, False, n + 1, g, a, c, key)

    def close(self):
        p, sealed, n, g, a, c, _ = self.header
        if sealed:
            raise ValueError("closed")
        if n and (n - 1) % 4:
            a += self._commit(g)
            g += 1
        self.data[start(8) :] = bytes(2 * WIDTH)
        HEAD.pack_into(self.data, 0, p, True, n, g, a, c, b"")

    def read(self):
        _, sealed, _, g, *_ = self.header
        if not sealed:
            raise ValueError("not sealed")
        return sorted(
            (self.info(j), bytes(self.data[start(j) + INFO.size : start(j + 1)]))
            for j in range(min(g, 8))
        )
