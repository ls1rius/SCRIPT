"""Full-size image grid with delayed JPEG encoding and compact version checkpoints."""

import struct
import numpy as np
from script_core.lv_compact import (
    Compact,
    HEAD,
    BASE,
    BOOK,
    CAP,
    LOG,
    SMALL,
    ROOM,
    HEADER,
)
from script_core.lv_mixed import change
from script_core.online_retention import spread
from script_core.reserved_index import fit

COUNT = 169
META = struct.Struct("<?QQ")
STRIDE = SMALL + 4
SIZE = LOG + META.size + COUNT * STRIDE
assert SIZE == 1048260


class Grid:
    __slots__ = ("data",)

    def __init__(self):
        self.data = bytearray(SIZE - LOG)

    @property
    def header(self):
        closed, n, w = META.unpack_from(self.data)
        return b"U", closed, n, n, w

    def slot(self, j):
        if not 0 <= j < COUNT:
            raise IndexError(j)
        off = META.size + j * STRIDE
        return memoryview(self.data)[off : off + STRIDE]

    def ordinal(self, j):
        return struct.unpack_from("<I", self.slot(j))[0]

    def push(self, packet):
        _, closed, n, _, writes = self.header
        if closed:
            raise ValueError("sealed")
        victim = change(n, COUNT)
        if victim is not None:
            if not HEADER.unpack_from(packet)[1]:
                raise ValueError("missing image")
            j = (
                n
                if n < COUNT
                else next(j for j in range(COUNT) if self.ordinal(j) == victim)
            )
            self.slot(j)[:] = struct.pack("<I", n) + packet
            writes += 1
        META.pack_into(self.data, 0, False, n + 1, writes)

    def close(self):
        self.data[0] = 1


class Expanded(Compact):
    __slots__ = ()

    def __init__(self, source, book):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32:
            raise ValueError("source")
        self.log = bytearray(LOG)
        self.images = Grid()
        HEAD.pack_into(self.log, 0, b"EX16", source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    def push(self, packet, key, matrix):
        n = self.header[2]
        if n >= 2**32 or key.dtype != np.int8 or key.shape != (768,):
            raise ValueError("ordinal or key")
        ms, length = HEADER.unpack_from(packet)
        if not length or length + HEADER.size != len(packet):
            raise ValueError("packet")
        view = fit(packet, ROOM) if change(n, COUNT) is not None else HEADER.pack(ms, 0)
        super().push(view.ljust(ROOM, b"\0") + key.tobytes(), matrix)

    def evidence(self, i):
        n = self.header[2]
        if not 0 <= i < n:
            raise LookupError(i)
        for j in range(min(COUNT, n)):
            if self.images.ordinal(j) == i:
                v = bytes(self.images.slot(j)[4:])
                if i >= n - CAP and HEADER.unpack_from(v)[0] != self.at(i)[0]:
                    raise ValueError("broken link")
                return v
        return None

    def encode(self):
        assert len(self.log) + len(self.images.data) == SIZE
        return bytes(self.log) + bytes(self.images.data)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        x = cls.__new__(cls)
        x.log = bytearray(b[:LOG])
        x.images = Grid()
        x.images.data[:] = b[LOG:]
        n = x.header[2]
        if x.header[0] != b"EX16" or n != x.images.header[2]:
            raise ValueError("header")
        if sorted(x.images.ordinal(j) for j in range(min(n, COUNT))) != spread(
            n, COUNT
        ):
            raise ValueError("grid")
        return x
