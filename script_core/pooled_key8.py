"""Variable-length keyed JPEGs share free bytes with up to three unencoded packets."""

import numpy as np

from script_core.equal_bytes import SMALL
from script_core.live_index import valid_packet
from script_core.long_memory import COUNT, SLOT
from script_core.online_retention import spread
from script_core.packet_key8 import ROOM, Key8, quantize
from script_core.packet_stream import COUNTER
from script_core.reserved_index import fit
from script_core.sealed_index import DIM, HEADER, decode

BITMAP = (COUNT + 7) // 8
BASE = COUNTER.size + BITMAP
LIMIT = 2**20
assert BASE + COUNT * SMALL <= LIMIT


class PooledKey8:
    def __init__(self):
        self.n = 0
        self.entries = {}

    @property
    def size(self):
        return BASE + sum(map(len, self.entries.values()))

    @property
    def pending(self):
        return [
            j for j, v in self.entries.items() if len(v) == 8 + HEADER.unpack_from(v)[1]
        ]

    def _commit(self, group, encode):
        if not group:
            return 0
        images = [decode(v[8:]) for _, v in group]
        vectors = encode(images + [images[-1]] * (4 - len(images)))
        if len(vectors) != 4:
            raise ValueError("expected four encodings")
        complete = {
            j: fit(p, ROOM) + quantize(vectors[i]).tobytes()
            for i, (j, p) in enumerate(group)
        }
        self.entries.update(complete)
        return len(group)

    def push(self, packet, encode):
        if self.n == 2**32 - 1:
            raise OverflowError("stream exhausted")
        sites = spread(self.n + 1, COUNT)
        if (packet is not None) != (self.n in sites):
            raise ValueError("wrong admission")
        written = lost = 0
        if packet is not None:
            valid_packet(packet)
            if (
                self.entries
                and HEADER.unpack_from(packet)[0]
                <= HEADER.unpack_from(self.entries[next(reversed(self.entries))])[0]
            ):
                raise ValueError("timestamp order")
            drop = self.entries.keys() - set(sites)
            waiting = self.pending
            lost = len(drop.intersection(waiting))
            group = [(j, self.entries[j]) for j in waiting if j not in drop]
            retained = self.size - sum(len(self.entries[j]) for j in drop)
            if len(group) == 3 or retained + len(packet) > LIMIT:
                written = self._commit(group + [(self.n, packet)], encode)
            else:
                self.entries[self.n] = bytes(packet)
            for j in drop:
                self.entries.pop(j)
        self.n += 1
        assert list(self.entries) == sites and self.size <= LIMIT
        return written, lost

    def flush(self, encode):
        if self.n < COUNT:
            raise ValueError("incomplete memory")
        count = self._commit([(j, self.entries[j]) for j in self.pending], encode)
        assert self.size <= LIMIT
        return count

    def dump(self):
        pending = set(self.pending)
        mask = sum(1 << i for i, j in enumerate(self.entries) if j in pending)
        data = (
            COUNTER.pack(self.n)
            + mask.to_bytes(BITMAP, "little")
            + b"".join(self.entries.values())
        )
        assert len(data) == self.size <= LIMIT
        return data

    @classmethod
    def restore(cls, data):
        if not BASE <= len(data) <= LIMIT:
            raise ValueError("invalid length")
        x = cls()
        x.n = COUNTER.unpack_from(data)[0]
        mask = int.from_bytes(data[COUNTER.size : BASE], "little")
        if mask.bit_count() > 3 or mask >> min(COUNT, x.n):
            raise ValueError("invalid pending mask")
        pos = BASE
        last = -1
        for i, j in enumerate(spread(x.n, COUNT)):
            if pos + 8 > len(data):
                raise ValueError("truncated header")
            t, n = HEADER.unpack_from(data, pos)
            pending = (mask >> i) & 1
            end = pos + 8 + n + (0 if pending else DIM)
            if (
                t <= last
                or not 0 < n <= (SLOT if pending else ROOM) - 8
                or end > len(data)
            ):
                raise ValueError("invalid record")
            if not pending:
                v = np.frombuffer(data, dtype=np.int8, count=DIM, offset=end - DIM)
                if v.min() < -127 or abs(v).max() != 127:
                    raise ValueError("invalid signed key")
            x.entries[j] = bytes(data[pos:end])
            last = t
            pos = end
        if pos != len(data):
            raise ValueError("trailing bytes")
        return x

    def matrix(self):
        if self.n < COUNT or self.pending:
            raise ValueError("finish pending images first")
        return (
            np.frombuffer(
                b"".join(v[-DIM:] for v in self.entries.values()), dtype=np.int8
            )
            .reshape(COUNT, DIM)
            .copy()
        )

    def canonical(self):
        """Convert only a completed state to the fixed-width interchange format."""
        if self.n < COUNT or self.pending:
            raise ValueError("finish pending images first")
        raw = COUNTER.pack(self.n) + b"".join(
            v[:-DIM].ljust(ROOM, b"\0") + v[-DIM:] for v in self.entries.values()
        )
        return Key8.restore(raw)
