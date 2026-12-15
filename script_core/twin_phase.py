"""Two transitions per block at 2Hz. The source of the strongest transition is retained."""

import math
from script_core.twin_edge import HEAD, INFO, start, YUV, WIDTH
from script_core.twin_victim import Matched, SHADOW, SIZE, CORE


class Phase(Matched):
    __slots__ = ()

    def __init__(self, mode):
        super().__init__(mode)
        self.data[0] = ord("2")

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        mode, *scores = SHADOW.unpack_from(b, CORE)
        s = cls(mode.decode())
        s.data[:] = b[:CORE]
        s.shadow = bytes(b[CORE:])
        magic, closed, n, g, a, c, _ = s.header
        if (
            magic != b"2"
            or g != max(0, n - 1 + int(closed)) // 2
            or not min(8, g) <= a <= g
            or not g <= c <= n
            or max(scores) > 768
            or sorted(scores, reverse=True) != scores
        ):
            raise ValueError("header")
        return s

    def push(self, t, pixels, key):
        p, closed, n, g, a, c, prior = self.header
        if (
            closed
            or len(key) != 96
            or len(pixels) != YUV
            or t < 0
            or not math.isfinite(t)
        ):
            raise ValueError("input")
        if n:
            prev = self.info(9)[1]
            if t <= prev:
                raise ValueError("time")
            score = (
                int.from_bytes(key, "little") ^ int.from_bytes(prior, "little")
            ).bit_count()
            if n % 2 or score > self.info(8)[2]:
                INFO.pack_into(self.data, start(8), n - 1, prev, score, n - 1)
                self.data[start(8) + INFO.size : start(9)] = memoryview(self.data)[
                    start(9) + INFO.size :
                ]
                c += 1
            if not n % 2:
                a += self._commit(g)
                g += 1
        INFO.pack_into(self.data, start(9), n, t, 0, n)
        self.data[start(9) + INFO.size :] = pixels
        HEAD.pack_into(self.data, 0, p, False, n + 1, g, a, c, key)

    def close(self):
        p, closed, n, g, a, c, _ = self.header
        if closed:
            raise ValueError("closed")
        if n and not n % 2:
            a += self._commit(g)
            g += 1
        self.data[start(8) :] = bytes(2 * WIDTH)
        HEAD.pack_into(self.data, 0, p, True, n, g, a, c, b"")
