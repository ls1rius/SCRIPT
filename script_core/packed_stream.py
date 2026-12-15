"""Batch image encodes using only the space recovered from shorter keys."""

import struct

import numpy as np

from script_core.equal_bytes import LIMIT
from script_core.key_codec import layout, pack, unpack
from script_core.live_index import valid_packet
from script_core.long_memory import COUNT, SLOT
from script_core.online_retention import spread
from script_core.packet_key8 import ROOM
from script_core.packet_stream import COUNTER
from script_core.reserved_index import fit
from script_core.sealed_index import HEADER, decode

TAG = struct.Struct("<IB")
WIDTH = layout(6, "mix")
READY = ROOM + WIDTH
MAXIMUM = COUNTER.size + COUNT * TAG.size + (COUNT - 3) * READY + 3 * SLOT
assert MAXIMUM <= LIMIT < MAXIMUM + SLOT - READY


class PackedStream:
    def __init__(self):
        self.n = 0
        self.entries = {}

    @property
    def pending(self):
        return [j for j, v in self.entries.items() if len(v) == SLOT]

    @property
    def size(self):
        return (
            COUNTER.size
            + len(self.entries) * TAG.size
            + sum(map(len, self.entries.values()))
        )

    def _commit(self, group, encode):
        if not group:
            return 0
        images = [decode(v[8 : 8 + HEADER.unpack_from(v)[1]]) for _, v in group]
        codes = pack(encode(images), 6, "mix")
        ready = []
        for (ordinal, p), code in zip(group, codes, strict=True):
            packet = p[: 8 + HEADER.unpack_from(p)[1]]
            ready.append(
                (ordinal, fit(packet, ROOM).ljust(ROOM, b"\0") + code.tobytes())
            )
        self.entries.update(ready)
        return len(ready)

    def push(self, packet, encode, *, eager=False):
        want = spread(self.n + 1, COUNT)
        if (packet is not None) != (self.n in want):
            raise ValueError("missing or extraneous admission")
        calls = lost = 0
        if packet is not None:
            valid_packet(packet)
            if (
                self.entries
                and HEADER.unpack_from(packet)[0]
                <= HEADER.unpack_from(self.entries[next(reversed(self.entries))])[0]
            ):
                raise ValueError("timestamp order")
            for i in self.entries.keys() - set(want):
                lost += int(len(self.entries.pop(i)) == SLOT)
            waiting = self.pending
            if eager or len(waiting) == 3:
                group = [(i, self.entries[i]) for i in waiting] + [(self.n, packet)]
                calls = self._commit(group, encode)
            else:
                self.entries[self.n] = packet.ljust(SLOT, b"\0")
        self.n += 1
        assert list(self.entries) == want and self.size <= MAXIMUM
        return calls, lost

    def flush(self, encode):
        if self.n < COUNT:
            raise ValueError("incomplete memory")
        return self._commit([(i, self.entries[i]) for i in self.pending], encode)

    def codes(self):
        if len(self.entries) != COUNT or self.pending:
            raise ValueError("flush before scoring")
        return np.frombuffer(
            b"".join(v[ROOM:] for v in self.entries.values()), dtype=np.uint8
        ).reshape(COUNT, WIDTH)

    def matrix(self):
        return unpack(self.codes(), 6, "mix")

    def dump(self):
        data = COUNTER.pack(self.n) + b"".join(
            TAG.pack(j, int(len(v) == SLOT)) + v for j, v in self.entries.items()
        )
        assert len(data) == self.size <= MAXIMUM
        return data

    @classmethod
    def restore(cls, data):
        if not COUNTER.size <= len(data) <= MAXIMUM:
            raise ValueError("bad state length")
        x = cls()
        x.n = COUNTER.unpack_from(data)[0]
        start = COUNTER.size
        last = -1
        for expected in spread(x.n, COUNT):
            if start + TAG.size > len(data):
                raise ValueError("missing packet")
            j, flag = TAG.unpack_from(data, start)
            start += TAG.size
            size = SLOT if flag else READY
            limit = SLOT if flag else ROOM
            if j != expected or flag > 1 or start + size > len(data):
                raise ValueError("bad slot layout")
            v = data[start : start + size]
            t, n = HEADER.unpack_from(v)
            if t <= last or not 0 < n <= limit - 8 or any(v[8 + n : limit]):
                raise ValueError("bad packet")
            if not flag:
                unpack(
                    np.frombuffer(v, dtype=np.uint8, offset=ROOM).reshape(1, -1),
                    6,
                    "mix",
                )
            x.entries[j] = v
            start += size
            last = t
        if len(x.pending) > 3 or start != len(data):
            raise ValueError("extra bytes or deferred slots")
        return x
