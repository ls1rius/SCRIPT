"""Single-pass, fixed-size Key8 transition and spread stores."""

import struct
import numpy as np
from script_core.online_retention import spread
from script_core.packet_key8 import SMALL, ROOM, HEADER

COUNT = 152
HEAD = struct.Struct("<c?III")
META = struct.Struct("<IIH")
STRIDE = META.size + SMALL
SIZE = HEAD.size + (COUNT + 2) * STRIDE
ARMS = "PDFU"
assert SIZE <= 2**20


def slot(j):
    return HEAD.size + j * STRIDE


class Store:
    __slots__ = ("data",)

    def __init__(self, a):
        if a not in tuple(ARMS):
            raise ValueError("arm")
        self.data = bytearray(SIZE)
        HEAD.pack_into(self.data, 0, a.encode(), False, 0, 0, 0)

    @property
    def header(self):
        return HEAD.unpack_from(self.data)

    def info(self, j):
        return META.unpack_from(self.data, slot(j))

    def payload(self, j):
        return memoryview(self.data)[slot(j) + META.size : slot(j + 1)]

    def put(self, j, i, src, diff, packet):
        META.pack_into(self.data, slot(j), i, src, diff)
        self.payload(j)[:] = packet

    def commit(self, g):
        def rank(j):
            _, src, d = self.info(j)
            return d, -src

        target = g if g < COUNT else min(range(COUNT), key=rank)
        if g >= COUNT and rank(COUNT) <= rank(target):
            return 0
        self.put(target, *self.info(COUNT), self.payload(COUNT))
        return 1

    def push(self, packet):
        a, closed, i, g, w = self.header
        if closed or len(packet) != SMALL:
            raise ValueError("bad push")
        if a == b"U":
            sites = spread(i + 1, COUNT)
            if sites[-1] == i:
                if i < COUNT:
                    j = i
                else:
                    keep = set(sites)
                    j = next(j for j in range(COUNT) if self.info(j)[0] not in keep)
                self.put(j, i, i, 0, packet)
                w += 1
            g += 1
        else:
            if i:
                prev = self.payload(COUNT + 1)
                if HEADER.unpack_from(prev)[0] >= HEADER.unpack_from(packet)[0]:
                    raise ValueError("bad order")
                get = lambda v: np.frombuffer(v, np.int8, offset=ROOM) >= 0
                jump = int(np.count_nonzero(get(prev) != get(packet)))
                if i % 4 == 1 or jump > self.info(COUNT)[2]:
                    if a == b"F" and i % 4 != 1:
                        META.pack_into(
                            self.data, slot(COUNT), self.info(COUNT)[0], i - 1, jump
                        )
                    elif a == b"D":
                        self.put(COUNT, i, i - 1, jump, packet)
                    else:
                        self.put(COUNT, i - 1, i - 1, jump, prev)
                if i % 4 == 0:
                    w += self.commit(g)
                    g += 1
            self.put(COUNT + 1, i, i, 0, packet)
        HEAD.pack_into(self.data, 0, a, False, i + 1, g, w)

    def close(self):
        a, closed, i, g, w = self.header
        if closed:
            raise ValueError("already sealed")
        if a != b"U" and i and (i - 1) % 4:
            w += self.commit(g)
            g += 1
        self.data[slot(COUNT) :] = bytes(2 * STRIDE)
        HEAD.pack_into(self.data, 0, a, True, i, g, w)

    @classmethod
    def read(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        a, closed, n, g, w = HEAD.unpack_from(buf)
        if not closed or g < COUNT or not COUNT <= w <= g or any(buf[slot(COUNT) :]):
            raise ValueError("not complete")
        return sorted(
            (META.unpack_from(buf, slot(j)), buf[slot(j) + META.size : slot(j + 1)])
            for j in range(COUNT)
        )
