"""Independent signals for block retention and representative selection."""

import math
import numpy as np
from script_core.twin_edge import Edge, HEAD, INFO, YUV, SIZE, start

MODES = ("CC", "CL", "LC", "LL")
Y = 196 * 336


def unpack(row):
    i, t, _, packed = row
    return i, t, packed >> 32, packed & 0xFFFFFFFF


class Signal(Edge):
    __slots__ = ()

    def __init__(self, mode):
        super().__init__("P")
        self.data[0] = 65 + MODES.index(mode)

    @property
    def mode(self):
        m = self.data[0] - 65
        if not 0 <= m < 4:
            raise ValueError("mode")
        return MODES[m]

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        s = cls("CC")
        s.data[:] = buf
        _, closed, n, g, a, c, prior = s.header
        if (
            g != (max(0, n - 1) + 3 * closed) // 4
            or not min(g, 8) <= a <= g
            or not g <= c <= n
        ):
            raise ValueError("counts")
        if (s.mode == "LL" or closed) and any(prior):
            raise ValueError("prior")
        if closed and any(buf[start(8) :]):
            raise ValueError("scratch")
        if len(set(s.info(i)[0] // 4 for i in range(min(g, 8)))) != min(g, 8):
            raise ValueError("duplicate blocks")
        return s

    def _commit(self, g):
        def rank(j):
            i, _, peak, _ = unpack(self.info(j))
            return peak, -i

        j = g if g < 8 else min(range(8), key=rank)
        if g >= 8 and rank(j) >= rank(8):
            return 0
        self.data[start(j) : start(j + 1)] = memoryview(self.data)[start(8) : start(9)]
        return 1

    def push(self, t, pixels, key=None):
        p, sealed, n, g, a, c, prior = self.header
        mode = self.mode
        if sealed or len(pixels) != YUV or not math.isfinite(t) or t < 0:
            raise ValueError("frame")
        if mode == "LL":
            if key is not None:
                raise ValueError("model-free")
            key = bytes(96)
        if len(key) != 96:
            raise ValueError("key")
        if n:
            last = self.info(9)[1]
            if t <= last:
                raise ValueError("time")
            prev = memoryview(self.data)[start(9) + INFO.size :]
            scores = {}
            if "C" in mode:
                scores["C"] = (
                    int.from_bytes(prior, "little") ^ int.from_bytes(key, "little")
                ).bit_count()
            if "L" in mode:
                x = np.frombuffer(prev, np.uint8, Y)
                y = np.frombuffer(pixels, np.uint8, Y)
                scores["L"] = int(np.abs(np.subtract(x, y, dtype=np.int16)).sum())
            i, ts, peak, best = unpack(self.info(8))
            first = n % 4 == 1
            if first or scores[mode[1]] > best:
                i, ts, best = n - 1, last, scores[mode[1]]
                self.data[start(8) + INFO.size : start(9)] = prev
                c += 1
            peak = max(0 if first else peak, scores[mode[0]])
            INFO.pack_into(self.data, start(8), i, ts, 0, (peak << 32) | best)
            if n % 4 == 0:
                a += self._commit(g)
                g += 1
        INFO.pack_into(self.data, start(9), n, t, 0, 0)
        self.data[start(9) + INFO.size :] = pixels
        HEAD.pack_into(self.data, 0, p, False, n + 1, g, a, c, key)
