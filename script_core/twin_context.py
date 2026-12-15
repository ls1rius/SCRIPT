"""Bounded causal metadata for paired thumbnails with 16-transition commits."""

import struct
import numpy as np

HEAD = struct.Struct("<c?III")
ENTRY = struct.Struct(
    "<IIII"
)  # source, raw peak, exact contrast numerator and denominator
BASE = HEAD.size + 3 * ENTRY.size
RING = 20
SIZE = BASE + 96 * RING


class Context:
    __slots__ = ("data",)

    def __init__(self, mode):
        if mode not in tuple("GCIE"):
            raise ValueError(mode)
        self.data = bytearray(SIZE)
        self.data[0] = ord(mode)

    @property
    def header(self):
        return HEAD.unpack_from(self.data)

    def entry(self, j):
        return ENTRY.unpack_from(self.data, HEAD.size + j * ENTRY.size)

    def put(self, j, i, v, n):
        mode = self.data[0]
        if mode == ord("G"):
            num, den = v, 1
        elif mode == ord("E"):
            num, den = 0, 1
        else:
            r = 1 if mode == ord("I") else 4
            a, b = max(0, i + 1 - r), min(n, i + 1 + r)
            assert a >= n - RING and b > i + 1
            keys = np.frombuffer(self.data, dtype=np.uint8, offset=BASE).reshape(
                RING, 96
            )
            bits = np.unpackbits(keys[np.arange(a, b) % RING], axis=1)
            l = i + 1 - a
            h = b - i - 1
            delta = (
                bits[:l].sum(0, dtype=np.int32) * h
                - bits[l:].sum(0, dtype=np.int32) * l
            )
            num, den = int(delta @ delta), (l * h) ** 2
        ENTRY.pack_into(self.data, HEAD.size + j * ENTRY.size, i, v, num, den)

    def offer(self, i, v, n):
        j = (n - 2) // 16
        if j >= 3:
            j = 0
            for m in (1, 2):
                a, _, x, y = self.entry(m)
                b, _, z, w = self.entry(j)
                if (x * w, -a) < (z * y, -b):
                    j = m
        self.put(j, i, v, n)

    def push(self, key, jump):
        p, closed, n, i, v = self.header
        if closed or len(key) != 96 or not 0 <= jump <= 336 * 196 * 255:
            raise ValueError("input")
        pos = BASE + n % RING * 96
        self.data[pos : pos + 96] = key
        if n:
            # Extend the newest pending right window on each actual arrival.
            if p == b"C" and n % 16 in (1, 2, 3):
                for j in range(min(3, (n - 1) // 16)):
                    t, s, _, _ = self.entry(j)
                    if t + 4 >= n:
                        self.put(j, t, s, n + 1)
            if n % 16 == 1 or jump > v:
                i, v = n - 1, jump
            if n % 16 == 0:
                self.offer(i, v, n + 1)
        HEAD.pack_into(self.data, 0, p, False, n + 1, i, v)

    def close(self):
        p, closed, n, i, v = self.header
        if closed:
            raise ValueError("closed")
        if n and (n - 1) % 16:
            self.offer(i, v, n)
        self.data[BASE:] = bytes(SIZE - BASE)
        HEAD.pack_into(self.data, 0, p, True, n, 0, 0)

    def sites(self):
        _, closed, n, _, _ = self.header
        return sorted(
            (self.entry(j) for j in range(min(3, (max(n - 1, 0) + 15 * closed) // 16))),
            key=lambda t: (-t[1], t[0]),
        )

    @classmethod
    def restore(cls, data):
        if len(data) != SIZE:
            raise ValueError("size")
        obj = cls(chr(data[0]))
        obj.data[:] = data
        if obj.header[1] and any(data[BASE:]):
            raise ValueError("scratch")
        return obj
