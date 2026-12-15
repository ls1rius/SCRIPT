"""One fixed-size buffer for a query-free dyadic packet stream."""

import struct

from script_core.equal_bytes import LIMIT
from script_core.long_memory import COUNT
from script_core.nested_memory import rank
from script_core.online_retention import spread
from script_core.reserved_index import fit
from script_core.sealed_index import HEADER

COUNTER = struct.Struct("<I")


class PacketStream:
    """Only storage depends on the input stream. Sites are derivable from the counter."""

    __slots__ = ("capacity", "storage")

    def __init__(self, capacity=COUNT):
        if capacity not in (64, 96, 128, 192):
            raise ValueError("unsupported slot count")
        self.capacity = capacity
        self.storage = bytearray(4 + capacity * ((LIMIT - 4) // capacity))

    @property
    def n(self):
        return COUNTER.unpack_from(self.storage)[0]

    @staticmethod
    def make_slot(packet, size, encode):
        if encode is not None:
            raise ValueError("unexpected encoder")
        return fit(packet, size).ljust(size, b"\0")

    @staticmethod
    def verify_record(data, start, size, n):
        if not 0 < n <= size - 8 or any(data[start + 8 + n : start + size]):
            raise ValueError("bad JPEG length or padding")

    def push(self, packet, encode=None):
        capacity = self.capacity
        size = (LIMIT - 4) // capacity
        if len(self.storage) != 4 + size * capacity:
            raise ValueError("wrong stream shape")
        n = self.n
        if n == 2**32 - 1:
            raise OverflowError("stream exhausted")
        pos = n
        if n >= capacity:
            existing = spread(n, capacity)
            worst = max(existing, key=rank)
            if rank(n) > rank(worst):
                COUNTER.pack_into(self.storage, 0, n + 1)
                return False
            pos = existing.index(worst)
        if packet is None:
            raise ValueError("admitted image missing")
        data = self.make_slot(packet, size, encode)
        if len(data) != size:
            raise ValueError("incorrect slot length")
        if n:
            prev = 4 + (min(capacity, n) - 1) * size
            if HEADER.unpack_from(self.storage, prev)[0] >= HEADER.unpack_from(data)[0]:
                raise ValueError("non-increasing admitted timestamp")
        # A moving slice is at most a single slot, separate from persistent state.
        last = min(n, capacity - 1)
        for i in range(pos, last):
            begin = 4 + i * size
            self.storage[begin : begin + size] = self.storage[
                begin + size : begin + 2 * size
            ]
        start = 4 + last * size
        self.storage[start : start + size] = data
        COUNTER.pack_into(self.storage, 0, n + 1)
        return True

    @classmethod
    def restore(cls, data, capacity=COUNT):
        stream = cls(capacity)
        if len(data) != len(stream.storage):
            raise ValueError("bad length")
        stream.storage[:] = data
        size = (LIMIT - 4) // capacity
        last = -1
        for i in range(min(capacity, stream.n)):
            start = 4 + i * size
            t, n = HEADER.unpack_from(data, start)
            cls.verify_record(data, start, size, n)
            if t <= last:
                raise ValueError("bad record")
            last = t
        if any(data[4 + min(stream.n, capacity) * size :]):
            raise ValueError("nonzero vacant slots")
        return stream
