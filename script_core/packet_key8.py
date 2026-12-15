"""Separate the quality used for indexing from the quality retained for reading."""

import numpy as np

from script_core.equal_bytes import SMALL
from script_core.long_memory import COUNT, SLOT
from script_core.packet_stream import PacketStream
from script_core.reserved_index import fit
from script_core.sealed_index import DIM, HEADER, decode, exact

ROOM = SMALL - DIM


def quantize(x):
    v = np.asarray(x, dtype=np.float32)
    if v.shape != (DIM,) or not np.isfinite(v).all() or not np.any(v):
        raise ValueError("invalid visual key")
    return np.rint((v / np.max(np.abs(v))) * 127).astype(np.int8)


class Key8(PacketStream):
    __slots__ = ()

    def __init__(self, capacity=COUNT):
        if capacity != COUNT:
            raise ValueError("requires 192 slots")
        super().__init__(capacity)

    @staticmethod
    def make_slot(packet, size, encode):
        if size != SMALL:
            raise ValueError("bad key slot")
        small = fit(packet, ROOM)
        code = quantize(encode(decode(packet[8:])))
        return small.ljust(ROOM, b"\0") + code.tobytes()

    @staticmethod
    def verify_record(data, start, size, n):
        PacketStream.verify_record(data, start, ROOM, n)
        key = np.frombuffer(data, offset=start + ROOM, count=DIM, dtype=np.int8)
        if size != SMALL or key.min() < -127 or np.max(np.abs(key)) != 127:
            raise ValueError("corrupt visual key")

    def matrix(self):
        if self.n < COUNT:
            raise ValueError("incomplete cache")
        return np.ndarray(
            (COUNT, DIM),
            dtype=np.int8,
            buffer=self.storage,
            offset=4 + ROOM,
            strides=(SMALL, 1),
        ).copy()

    def times(self):
        return [
            HEADER.unpack_from(self.storage, 4 + j * SMALL)[0] / 1000
            for j in range(min(self.n, COUNT))
        ]

    def image(self, j):
        if not 0 <= j < min(self.n, COUNT):
            raise IndexError(j)
        pos = 4 + j * SMALL
        _, n = HEADER.unpack_from(self.storage, pos)
        return decode(self.storage[pos + 8 : pos + 8 + n])


def build_end(source, encode):
    """Apply the single-image admission transform to the surviving packets."""
    result = Key8()
    with source.open("rb") as f:
        result.storage[:4] = exact(f, 4)
        for j in range(COUNT):
            record = exact(f, SLOT)
            _, n = HEADER.unpack_from(record)
            result.storage[4 + j * SMALL : 4 + (j + 1) * SMALL] = Key8.make_slot(
                record[: 8 + n], SMALL, encode
            )
        assert result.n >= COUNT and not f.read(1)
    return result
