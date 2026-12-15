"""Bounded exact journal with 16-row restart blocks and two edge states."""

import struct
import numpy as np
from script_core.lv_journal import (
    Journal,
    HEAD,
    BASE,
    BOOK,
    CAP,
    IMAGES,
    Store,
    SMALL,
    ROOM,
    HEADER,
    update,
    classify,
    DTYPE,
)

STEP = 16
ROW = struct.Struct("<II")
CHECK = BASE + CAP * ROW.size
FIRST = CHECK + 3 * (CAP // STEP)
LAST = FIRST + 3
LOG = LAST + 3
SIZE = LOG + IMAGES
assert CAP % STEP == 0 and SIZE <= 2**20


def digits(v):
    return tuple((v >> i) & 15 for i in range(0, 20, 4))


def pack(v):
    return sum(int(x) << (4 * j) for j, x in enumerate(v))


def checkpoint(i):
    return CHECK + 3 * ((i % CAP) // STEP)


class Compact(Journal):
    __slots__ = ()

    def __init__(self, source, book):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32:
            raise ValueError("source")
        self.log = bytearray(LOG)
        self.images = Store("U")
        HEAD.pack_into(self.log, 0, b"CJ16", source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    def _checkpoint(self, addr):
        return digits(int.from_bytes(self.log[addr : addr + 3], "little"))

    def _row(self, i, previous=None, addr=None):
        ms, code = ROW.unpack_from(self.log, BASE + 8 * (i % CAP))
        raw = digits(code)
        jump = (code >> 20) & 1023
        reset = (code >> 30) & 1
        if addr is not None:
            state = self._checkpoint(addr)
        else:
            state, r = update(previous, raw, jump)
            if r != reset:
                raise ValueError("broken transition")
        return (ms, *raw, *state, jump, reset)

    def at(self, i):
        n = self.header[2]
        first = max(0, n - CAP)
        if not first <= i < n:
            raise LookupError("expired")
        if i == n - 1:
            return self._row(i, addr=LAST)
        j = max(first, i - i % STEP)
        row = self._row(j, addr=FIRST if j == first else checkpoint(j))
        for k in range(j + 1, i + 1):
            row = self._row(k, row)
        return row

    def records(self):
        n = self.header[2]
        first = max(n - CAP, 0)
        result = np.empty(n - first, dtype=DTYPE)
        prev = None
        for j in range(first, n):
            prev = self._row(j, prev, FIRST if j == first else None)
            result[j - first] = (prev[0], prev[1:6], prev[6:11], prev[11], prev[12])
        return result

    def push(self, packet, matrix):
        if len(packet) != SMALL or self.images.header[1]:
            raise ValueError("invalid packet or sealed")
        magic, src, n, prior = self.header
        prev = self.at(n - 1) if n else None
        ms = HEADER.unpack_from(packet)[0]
        if n and prev[0] >= ms:
            raise ValueError("time")
        key = np.frombuffer(packet, np.int8, offset=ROOM)
        if not np.any(key):
            raise ValueError("zero key")
        bits = np.packbits(key >= 0).tobytes()
        jump = (
            (
                int.from_bytes(bits, "little") ^ int.from_bytes(prior, "little")
            ).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(prev, raw, jump)
        record = pack(raw) | (jump << 20) | (int(reset) << 30)
        value = pack(state).to_bytes(3, "little")
        if n >= CAP:
            # Capture the next retained state before overwriting the oldest block.
            self.log[FIRST:LAST] = pack(self.at(n - CAP + 1)[6:11]).to_bytes(
                3, "little"
            )
        elif n == 0:
            self.log[FIRST:LAST] = value
        if n % STEP == 0:
            j = checkpoint(n)
            self.log[j : j + 3] = value
        self.log[LAST:LOG] = value
        ROW.pack_into(self.log, BASE + 8 * (n % CAP), ms, record)
        self.images.push(packet)
        HEAD.pack_into(self.log, 0, magic, src, n + 1, bits)

    def encode(self):
        assert len(self.log) + len(self.images.data) == SIZE
        return bytes(self.log) + bytes(self.images.data)

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(buf[:LOG])
        obj.images = Store("U")
        obj.images.data[:] = buf[LOG:]
        if (
            obj.header[0] != b"CJ16"
            or obj.images.header[0] != b"U"
            or obj.images.header[2] != obj.header[2]
        ):
            raise ValueError("header")
        return obj
