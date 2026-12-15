"""Three live confirmation images; no unconditional thumbnail encoding."""

import struct
import numpy as np
from script_core.lv_change_dependency import Dependency, endpoint, pair_victim
from script_core.lv_change_pairs import encode, PAIRS, SCRATCH
from script_core.lv_mixed import (
    LOG,
    META,
    HEAD,
    HEADER,
    LARGE,
    FULL,
    BOOK,
    BASE,
    PACKED,
    pos,
    classify,
    update,
    change,
    fit,
    SIZE,
    TINY,
    spread,
)

BYTES = SIZE - 2 * TINY


class Lazy(Dependency):
    __slots__ = ()

    def __init__(self, source, book):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32 or "\0" in source:
            raise ValueError("header")
        self.log = bytearray(LOG)
        self.images = bytearray(BYTES - LOG)
        HEAD.pack_into(self.log, 0, b"LC1J", source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    def slot(self, j):
        if not 0 <= j < SCRATCH + 3:
            raise IndexError(j)
        return super().slot(j)

    def close(self):
        closed, *counts = self.info
        if closed:
            raise ValueError("sealed")
        META.pack_into(self.images, 0, True, *counts)
        self.log[HEAD.size - 96 : HEAD.size] = bytes(96)
        self.images[-3 * TINY :] = bytes(3 * TINY)

    def encode(self):
        assert len(self.log) + len(self.images) == BYTES
        return bytes(self.log) + bytes(self.images)

    @classmethod
    def restore(cls, b):
        if len(b) != BYTES:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, prior = obj.header
        closed, w, count, updates = obj.info
        if (
            magic != b"LC1J"
            or not min(FULL, n) <= w <= n
            or not count <= min(n, updates)
            or updates > 3 * n
        ):
            raise ValueError("header")
        if closed and (any(prior) or any(obj.images[-3 * TINY :])):
            raise ValueError("scratch")
        if sorted(obj.ordinal(j) for j in range(min(n, FULL))) != spread(n, FULL):
            raise ValueError("grid")
        for j in range(FULL, obj.used(), 2):
            if not obj.ordinal(j) < obj.ordinal(j + 1) < n:
                raise ValueError("pair")
        return obj

    def push(self, packet, key, matrix):
        closed, w, pairs, updates = self.info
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
        victim = change(n, FULL)
        if victim is not None:
            dest = n if n < FULL else self.locate(victim)
            large = fit(packet, LARGE).ljust(LARGE, b"\0") + key.tobytes()
            if HEADER.unpack_from(large)[0] != ms:
                raise ValueError("wrong packet")
            self.slot(dest)[:] = struct.pack("<I", n) + large
            w += 1
        repeated = (
            []
            if reset
            else [
                j for j in (2, 3, 4) if state[j] and raw[j] == prev[1 + j] == state[j]
            ]
        )
        if repeated:
            small = encode(packet, key, n)
            switched = [
                j
                for j in range(2, 5)
                if state[j] and prev[6 + j] and state[j] != prev[6 + j]
            ]
            if switched:
                old = endpoint(self, switched, n)
                index = (
                    pairs
                    if pairs < PAIRS
                    else pair_victim(
                        self, n, (ms, *raw, *state, jump, reset), self.ordinal(old)
                    )
                )
                a = FULL + 2 * index
                if (
                    not HEADER.unpack_from(self.slot(old), 4)[1]
                    or self.ordinal(old) >= n
                ):
                    raise ValueError("missing old")
                self.slot(a)[:] = self.slot(old)
                self.slot(a + 1)[:] = small
                pairs += 1
            for j in repeated:
                self.slot(SCRATCH + j - 2)[:] = small
                updates += 1
        META.pack_into(self.images, 0, False, w, pairs, updates)
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(r << 4) | v for r, v in zip(raw, state)],
            jump,
            reset
        )
        HEAD.pack_into(self.log, 0, magic, src, n + 1, bits)
        return bool(repeated)
