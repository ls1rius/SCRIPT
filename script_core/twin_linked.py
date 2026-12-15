"""Top three adjacent pairs from disjoint blocks of four transitions."""

import math
import numpy as np
from script_core.twin_edge import HEAD, INFO, YUV, SIZE, start, Edge

ARMS = ["PL", "DL", "A", "B", "X", "Y"]


class Linked(Edge):
    __slots__ = ()

    def __init__(self):
        self.data = bytearray(SIZE)
        self.data[0] = ord("K")

    def rank(self, j):
        i, _, _, score = self.info(j)
        return score, -i

    def commit(self, g):
        j = 2 * g if g < 3 else min((0, 2, 4), key=self.rank)
        if g >= 3 and self.rank(j) >= self.rank(6):
            return 0
        self.data[start(j) : start(j + 2)] = memoryview(self.data)[start(6) : start(8)]
        return 1

    def store(self, j, i, t, score, pixels):
        INFO.pack_into(self.data, start(j), i, t, i % 4, score)
        self.data[start(j) + INFO.size : start(j + 1)] = pixels

    def push(self, t, pixels):
        p, closed, n, g, a, c, _ = self.header
        if closed or len(pixels) != YUV or not math.isfinite(t) or t < 0:
            raise ValueError("input")
        if n:
            last = self.info(8)[1]
            if last >= t:
                raise ValueError("time")
            prev = memoryview(self.data)[start(8) + INFO.size : start(9)]
            y = 336 * 196
            jump = int(
                np.abs(
                    np.subtract(
                        np.frombuffer(pixels, np.uint8, y),
                        np.frombuffer(prev, np.uint8, y),
                        dtype=np.int16,
                    )
                ).sum()
            )
            if n % 4 == 1 or jump > self.info(6)[3]:
                self.store(6, n - 1, last, jump, prev)
                self.store(7, n, t, jump, pixels)
                c += 1
            if n % 4 == 0:
                a += self.commit(g)
                g += 1
        self.store(8, n, t, 0, pixels)
        HEAD.pack_into(self.data, 0, p, False, n + 1, g, a, c, b"")

    def close(self):
        p, closed, n, g, a, c, _ = self.header
        if closed:
            raise ValueError("closed")
        if n and (n - 1) % 4:
            a += self.commit(g)
            g += 1
        self.data[start(6) :] = bytes(SIZE - start(6))
        HEAD.pack_into(self.data, 0, p, True, n, g, a, c, b"")

    @classmethod
    def restore(cls, data):
        if len(data) != SIZE:
            raise ValueError("size")
        x = cls()
        x.data[:] = data
        p, closed, n, g, a, c, key = x.header
        if (
            p != b"K"
            or any(key)
            or g != (max(0, n - 1) + 3 * closed) // 4
            or not min(3, g) <= a <= g
            or not g <= c <= n
            or any(data[start(6 if closed else 9) :])
        ):
            raise ValueError("header")
        for j in range(0, min(g, 3) * 2, 2):
            i, t, _, score = x.info(j)
            h, s, _, v = x.info(j + 1)
            if h != i + 1 or h >= n or t >= s or score != v:
                raise ValueError("pair")
        return x

    def plan(self):
        if not self.header[1] or self.header[3] < 2:
            raise ValueError("not ready")
        p, d = sorted(
            range(0, min(3, self.header[3]) * 2, 2), key=self.rank, reverse=True
        )[:2]
        plans = [(p, d), (p + 1, d + 1), (p, p + 1), (d, d + 1), (p, d + 1), (d, p + 1)]
        return {
            a: sorted(pair, key=lambda j: self.info(j)[0])
            for a, pair in zip(ARMS, plans)
        }

    def read(self, arm):
        return [
            (self.info(j), bytes(self.data[start(j) + INFO.size : start(j + 1)]))
            for j in self.plan()[arm]
        ]
