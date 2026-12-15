"""A causal full-size grid with small images retained on eviction."""

import struct
import numpy as np
from script_core.lv_mini import (
    Mini,
    thumbnail,
    HEAD,
    LOG,
    BOOK,
    BASE,
    pos,
    PACKED,
    HEADER,
    update,
    classify,
    ROOM,
    spread,
)
from script_core.lv_local import ROOM as LARGE
from script_core.reserved_index import fit

FULL = 152
COUNT = 177
META = struct.Struct("<?QQQ")
BIG = 4 + LARGE + 768
TINY = 4 + ROOM + 768
SIZE = LOG + META.size + FULL * BIG + (COUNT - FULL) * TINY
assert SIZE <= 2**20


def change(n, k):
    if n < k:
        return n
    half = 1 << ((n // k).bit_length() - 1)
    if n % half:
        return None
    now = spread(n + 1, k)
    if now[-1] != n:
        return None
    (victim,) = set(spread(n, k)) - set(now)
    return victim


class Mixed(Mini):
    __slots__ = ()

    def __init__(self, source, book):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32:
            raise ValueError("header")
        self.log = bytearray(LOG)
        self.images = bytearray(SIZE - LOG)
        HEAD.pack_into(self.log, 0, b"MIX1", source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    @property
    def info(self):
        return META.unpack_from(self.images)

    def slot(self, j):
        if not 0 <= j < COUNT:
            raise IndexError(j)
        start = META.size + min(j, FULL) * BIG + max(0, j - FULL) * TINY
        return memoryview(self.images)[start : start + (BIG if j < FULL else TINY)]

    def locate(self, i):
        return next(
            (j for j in range(min(COUNT, self.header[2])) if self.ordinal(j) == i), None
        )

    def push(self, packet, key, matrix):
        closed, w, s, d = self.info
        magic, src, n, prior = self.header
        if closed or n >= 2**32 or key.shape != (768,) or key.dtype != np.int8:
            raise ValueError("input")
        prev = self.at(n - 1) if n else None
        ms = HEADER.unpack_from(packet)[0]
        if n and prev[0] >= ms:
            raise ValueError("time")
        bits = np.packbits(key >= 0).tobytes()
        jump = (
            (int.from_bytes(bits, "big") ^ int.from_bytes(prior, "big")).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(prev, raw, jump)
        large = change(n, FULL)
        any_size = change(n, COUNT)
        if large is not None:
            assert any_size is not None
            j = n if n < FULL else self.locate(large)
            assert j < FULL
            new = (
                struct.pack("<I", n)
                + fit(packet, LARGE).ljust(LARGE, b"\0")
                + key.tobytes()
            )
        if any_size is not None and any_size != large:
            target = n if n < COUNT else self.locate(any_size)
            assert FULL <= target < COUNT
            if large is None:
                i, image, code = n, packet, key.tobytes()
            else:
                old = self.slot(j)
                _, length = HEADER.unpack_from(old, 4)
                i, image, code = large, bytes(old[4 : 12 + length]), bytes(old[-768:])
                d += 1
            self.slot(target)[:] = struct.pack("<I", i) + thumbnail(image)[0] + code
            s += 1
        if large is not None:
            self.slot(j)[:] = new
            w += 1
        META.pack_into(self.images, 0, False, w, s, d)
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(r << 4) | v for r, v in zip(raw, state)],
            jump,
            reset
        )
        HEAD.pack_into(self.log, 0, magic, src, n + 1, bits)

    def close(self):
        closed, *counts = self.info
        if closed:
            raise ValueError("sealed")
        META.pack_into(self.images, 0, True, *counts)
        self.log[HEAD.size - 96 : HEAD.size] = bytes(96)

    def encode(self):
        assert len(self.log) + len(self.images) == SIZE
        return bytes(self.log) + bytes(self.images)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, prior = obj.header
        closed, w, s, d = obj.info
        if (
            magic != b"MIX1"
            or closed
            and any(prior)
            or not d <= min(s, w)
            or not w + s - d <= n
        ):
            raise ValueError("header")
        for k in (FULL, COUNT):
            if sorted(obj.ordinal(i) for i in range(min(k, n))) != spread(n, k):
                raise ValueError("grid")
        return obj
