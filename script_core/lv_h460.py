"""Spend H4 key savings on a denser chronological grid."""

import struct
import numpy as np
from script_core.lv_h4 import (
    H4,
    LOG,
    META,
    HEAD,
    HEADER,
    PACKED,
    spread,
    thumbnail,
    compress,
    classify,
    update,
    pos,
)

COUNT = (2**20 - LOG - META.size) // H4.stride


def admit(n):
    if n < COUNT:
        return n
    half = 1 << ((n // COUNT).bit_length() - 1)
    if n % half:
        return None
    grid = spread(n + 1, COUNT)
    if grid[-1] != n:
        return None
    (drop,) = set(spread(n, COUNT)) - set(grid)
    return drop


class Wide(H4):
    __slots__ = ()
    magic = b"KH4W"
    size = LOG + META.size + COUNT * H4.stride

    def locate(self, i):
        return next(
            (j for j in range(min(COUNT, self.header[2])) if self.ordinal(j) == i), None
        )

    def push(self, packet, key, matrix):
        closed, w = self.info
        magic, src, n, prior = self.header
        if closed or n >= 2**32 or key.shape != (768,) or key.dtype != np.int8:
            raise ValueError("input")
        previous = self.at(n - 1) if n else None
        ms = HEADER.unpack_from(packet)[0]
        if n and previous[0] >= ms:
            raise ValueError("time")
        bits = np.packbits(key >= 0).tobytes()
        jump = (
            (int.from_bytes(bits, "big") ^ int.from_bytes(prior, "big")).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(previous, raw, jump)
        victim = admit(n)
        quality = None
        if victim is not None:
            dest = n if n < COUNT else self.locate(victim)
            image, quality = thumbnail(packet)
            self.slot(dest)[:] = struct.pack("<I", n) + image + compress(key, "H")
            META.pack_into(self.images, 0, False, w + 1)
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(r << 4) | s for r, s in zip(raw, state)],
            jump,
            reset
        )
        HEAD.pack_into(self.log, 0, magic, src, n + 1, bits)
        return quality

    @classmethod
    def restore(cls, b):
        if len(b) != cls.size:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, _ = obj.header
        if (
            magic != cls.magic
            or not min(n, COUNT) <= obj.info[1] <= n
            or sorted(obj.ordinal(i) for i in range(min(n, COUNT))) != spread(n, COUNT)
        ):
            raise ValueError("header or slots")
        return obj
