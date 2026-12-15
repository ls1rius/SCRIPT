"""Hold block admission and ranking fixed; vary the frame committed to each block."""

import math
import numpy as np
from script_core.twin_luma import Signal, HEAD, INFO, SIZE, YUV, Y, start, unpack


class Point(Signal):
    __slots__ = ()

    def __init__(self, policy):
        if policy not in ("D", "F"):
            raise ValueError("policy")
        super().__init__("LL")
        self.data[0] = ord(policy.lower())

    @property
    def mode(self):
        if self.data[0] not in b"df":
            raise ValueError("policy")
        return chr(self.data[0]).upper()

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        obj = cls(chr(buf[0]).upper())
        obj.data[:] = buf
        _, closed, n, g, a, c, prior = obj.header
        if (
            any(prior)
            or g != (max(0, n - 1) + 3 * closed) // 4
            or not min(8, g) <= a <= g
            or not g <= c <= n
        ):
            raise ValueError("header")
        if closed and any(buf[start(8) :]):
            raise ValueError("scratch")
        groups = set()
        for j in range(min(g, 8)):
            i, t, r, v = obj.info(j)
            u = i - 1 if obj.mode == "D" else i + r
            if (
                u < 0
                or u + 1 >= n
                or u % 4 != r
                or u // 4 >= g
                or u // 4 in groups
                or v >> 32 != v & 0xFFFFFFFF
                or v >> 32 > Y * 255
            ):
                raise ValueError("slot")
            groups.add(u // 4)
        return obj

    def push(self, t, pixels):
        p, closed, n, g, a, c, prior = self.header
        if closed or len(pixels) != YUV or not math.isfinite(t) or t < 0:
            raise ValueError("frame")
        if n:
            last = self.info(9)[1]
            if t <= last:
                raise ValueError("order")
            prev = memoryview(self.data)[start(9) + INFO.size :]
            x = np.frombuffer(prev, np.uint8, Y)
            y = np.frombuffer(pixels, np.uint8, Y)
            jump = int(np.abs(np.subtract(x, y, dtype=np.int16)).sum())
            i, stamp, peak, _ = unpack(self.info(8))
            first = n % 4 == 1
            if first or jump > peak:
                if self.mode == "D" or first:
                    i, stamp, img = (
                        (n, t, pixels) if self.mode == "D" else (n - 1, last, prev)
                    )
                    self.data[start(8) + INFO.size : start(9)] = img
                    c += 1
                INFO.pack_into(
                    self.data, start(8), i, stamp, (n - 1) % 4, (jump << 32) | jump
                )
            if n % 4 == 0:
                a += self._commit(g)
                g += 1
        INFO.pack_into(self.data, start(9), n, t, 0, 0)
        self.data[start(9) + INFO.size :] = pixels
        HEAD.pack_into(self.data, 0, p, False, n + 1, g, a, c, prior)
