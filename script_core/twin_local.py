"""Single running candidate for four blocks with causal local normalization."""

import struct, math
import numpy as np
from script_core.twin_linked import Linked, HEAD, INFO, YUV, SIZE, start

Y = 336 * 196
STATE = struct.Struct(
    "<7I"
)  # four peaks, running block peak, winning numerator and denominator
MODES = "GLF"


class Local(Linked):
    __slots__ = ()

    def __init__(self, mode):
        if mode not in tuple(MODES):
            raise ValueError("mode")
        super().__init__()
        self.data[0] = ord(mode)

    def commit(self, g):
        j = 2 * g if g < 3 else min((0, 2, 4), key=self.rank)
        self.data[start(j) : start(j + 2)] = memoryview(self.data)[start(6) : start(8)]
        return self.info(j)[0]

    def push(self, t, pixels):
        p, closed, n, g, a, c, buf = self.header
        if closed or len(pixels) != YUV or not math.isfinite(t) or t < 0:
            raise ValueError("frame")
        written = None
        if n:
            last = self.info(8)[1]
            if last >= t:
                raise ValueError("time")
            prev = memoryview(self.data)[start(8) + INFO.size : start(9)]
            jump = int(
                np.abs(
                    np.subtract(
                        np.frombuffer(pixels, np.uint8, Y),
                        np.frombuffer(prev, np.uint8, Y),
                        dtype=np.int16,
                    )
                ).sum()
            )
            *hist, peak, num, den = STATE.unpack_from(buf)
            block = (n - 1) // 4
            peak = max(peak, jump)
            count = max(1, min(block, 4))
            u, v = (jump * count, 4 * Y * count + sum(hist)) if p == b"L" else (jump, 1)
            if n % 16 == 1 or ((p != b"F" or block % 4 == 0) and u * den > num * v):
                self.store(6, n - 1, last, jump, prev)
                self.store(7, n, t, jump, pixels)
                num, den = u, v
                c += 1
            if n % 4 == 0:
                hist[block % 4] = peak
                peak = 0
            if n % 16 == 0:
                written = self.commit(g)
                g += 1
            buf = STATE.pack(*hist, peak, num, den)
        self.store(8, n, t, 0, pixels)
        HEAD.pack_into(self.data, 0, p, False, n + 1, g, g, c, buf)
        return written

    def close(self):
        p, closed, n, g, a, c, _ = self.header
        if closed:
            raise ValueError("closed")
        written = None
        if n and (n - 1) % 16:
            written = self.commit(g)
            g += 1
        self.data[start(6) :] = bytes(SIZE - start(6))
        HEAD.pack_into(self.data, 0, p, True, n, g, g, c, b"")
        return written

    @classmethod
    def restore(cls, data):
        if len(data) != SIZE:
            raise ValueError("size")
        x = cls(chr(data[0]))
        x.data[:] = data
        p, closed, n, g, a, c, buf = x.header
        if (
            g != a
            or g != (max(0, n - 1) + 15 * closed) // 16
            or not g <= c <= n
            or any(buf[0 if closed else STATE.size :])
            or any(data[start(6 if closed else 9) :])
        ):
            raise ValueError("header")
        for j in range(0, 2 * min(g, 3), 2):
            i, t, _, score = x.info(j)
            h, s, _, v = x.info(j + 1)
            if h != i + 1 or h >= n or t >= s or score != v:
                raise ValueError("pair")
        return x
