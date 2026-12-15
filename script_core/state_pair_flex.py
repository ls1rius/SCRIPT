"""Streaming admission over the same windows, with a global slot budget."""

import math
import struct

from script_core.state_pair import BLOCK, COUNT, GAP, SLOT
from script_core.state_pair_bank import validate

HEADER = struct.Struct("<II")
ITEM = struct.Struct("<d")
BASE = HEADER.size + ITEM.size * COUNT
SIZE = BASE + (2 * COUNT + GAP) * SLOT
assert SIZE <= 2**20


class Flex:
    __slots__ = ("storage",)

    def __init__(self):
        self.storage = bytearray(SIZE)

    def packet(self, i):
        off = BASE + i * SLOT
        length = 8 + struct.unpack_from("<I", self.storage, off + 4)[0]
        if not 8 < length <= SLOT:
            raise ValueError("bad length")
        return bytes(self.storage[off : off + length])

    def put(self, i, p):
        off = BASE + i * SLOT
        self.storage[off : off + SLOT] = p.ljust(SLOT, b"\0")

    def record(self, i):
        return (
            ITEM.unpack_from(self.storage, HEADER.size + i * ITEM.size)[0],
            struct.unpack_from("<I", self.storage, BASE + 2 * i * SLOT)[0] // 1000,
            i,
        )

    def push(self, packet, scorer):
        n, count = HEADER.unpack_from(self.storage)
        if validate(packet) != n:
            raise ValueError("clock")
        if n % BLOCK >= GAP:
            seq = [self.packet(2 * COUNT + t % GAP) for t in range(n - GAP, n)] + [
                packet
            ]
            value = float(scorer(seq))
            if not math.isfinite(value):
                raise ValueError("score")
            prev = [self.record(i) for i in range(count)]
            latest = max(prev, key=lambda r: r[1], default=None)
            if latest and n - GAP - latest[1] <= GAP:
                threshold, _, j = latest
            elif count == COUNT:
                threshold, _, j = min(prev, key=lambda r: (r[0], -r[1]))
            else:
                threshold, j = -math.inf, count
                count += 1
            if value > threshold:
                ITEM.pack_into(self.storage, HEADER.size + j * ITEM.size, value)
                self.put(2 * j, seq[0])
                self.put(2 * j + 1, packet)
        self.put(2 * COUNT + n % GAP, packet)
        HEADER.pack_into(self.storage, 0, n + 1, count)

    def read(self):
        n, count = HEADER.unpack_from(self.storage)
        if n > 4294968 or count > COUNT:
            raise ValueError("header")
        for t in range(max(0, n - GAP), n):
            if validate(self.packet(2 * COUNT + t % GAP)) != t:
                raise ValueError("ring")
        end = -1
        pairs = []
        for val, start, i in sorted(
            (self.record(i) for i in range(count)), key=lambda r: r[1]
        ):
            a, b = self.packet(2 * i), self.packet(2 * i + 1)
            if not (
                math.isfinite(val)
                and end < validate(a) == start
                and start + GAP == validate(b) < n
                and start % BLOCK < BLOCK - GAP
            ):
                raise ValueError("pair")
            end = start + GAP
            pairs.append((a, b))
        return pairs

    @classmethod
    def restore(cls, data):
        if len(data) != SIZE:
            raise ValueError("size")
        b = cls()
        b.storage[:] = data
        b.read()
        return b
