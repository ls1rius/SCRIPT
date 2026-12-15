"""Single-pass byte-accounted CLIP key cache over a dyadic JPEG stream."""

import io
import struct

import numpy as np

from script_core.long_memory import CAPACITY, COUNT, SLOT
from script_core.nested_memory import rank
from script_core.online_retention import spread
from script_core.sealed_index import BATCH, BLOCK, DIM, DTYPE, HEADER, decode, exact

SLOT_ID = struct.Struct("<IB")
COUNT_FIELD = struct.Struct("<I")


def valid_packet(packet):
    if not 8 < len(packet) <= SLOT or HEADER.unpack_from(packet)[1] + 8 != len(packet):
        raise ValueError("bad JPEG packet length")


def tape(stream):
    while data := stream.read(4):
        size = COUNT_FIELD.unpack(data)[0]
        if size > SLOT:
            raise ValueError("oversize packet")
        yield exact(stream, size) if size else None


def batch(packets, encode, pad=False):
    x = [decode(buf[8:]) for buf in packets]
    if not 0 < len(x) <= BATCH or (len(x) < BATCH and not pad):
        raise ValueError("bad batch")
    matrix = encode(x + [x[-1]] * (BATCH - len(x)))
    if (
        matrix.shape != (BATCH, DIM)
        or matrix.dtype != DTYPE
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("key format")
    return matrix[: len(x)]


class LiveIndex:
    """Only n, ordinal, flag, timestamp, length, payload and optional key persist."""

    def __init__(self, limit=CAPACITY):
        if limit > CAPACITY:
            raise ValueError("unsupported budget")
        self.n = 0
        self.records = {}
        self.keys = {}
        self.limit = limit

    @property
    def size(self):
        return (
            4
            + sum(SLOT_ID.size + len(v) for v in self.records.values())
            + BLOCK * len(self.keys)
        )

    @property
    def pending(self):
        return sorted(self.records.keys() - self.keys.keys(), key=rank)

    def push(self, packet, encode, *, allowance=BATCH - 1, policy="durable"):
        if not BATCH - 1 <= allowance <= COUNT or policy not in {"durable", "old"}:
            raise ValueError("invalid schedule")
        i = self.n
        want = spread(i + 1, COUNT)
        if (i in want) != (packet is not None):
            raise ValueError("arrival mask mismatch")
        if packet is None:
            if list(self.records) != want:
                raise ValueError("missing update")
            self.n += 1
            return 0, 0
        valid_packet(packet)
        if (
            self.records
            and HEADER.unpack_from(packet)[0]
            <= HEADER.unpack_from(self.records[next(reversed(self.records))])[0]
        ):
            raise ValueError("bad time")
        for j in self.records.keys() - set(want):
            del self.records[j]
            self.keys.pop(j, None)
        evicted = 0
        while self.size + len(packet) + SLOT_ID.size > self.limit:
            if not self.keys:
                raise ValueError("cannot fit JPEGs")
            del self.keys[max(self.keys, key=rank)]
            evicted += 1
        self.records[i] = packet
        self.n += 1
        assert list(self.records) == want
        encoded = 0
        while (
            len(self.records) - len(self.keys) > allowance
            and self.size + BLOCK * BATCH <= self.limit
        ):
            ids = (self.pending if policy == "durable" else sorted(self.pending))[
                :BATCH
            ]
            vec = batch([self.records[j] for j in ids], encode)
            for j, row in zip(ids, vec):
                self.keys[j] = row.tobytes()
            encoded += BATCH
        assert self.size <= self.limit
        return encoded, evicted

    def retrieve_keys(self, encode, *, writeback=False):
        """Optionally keep computed keys in priority order within the serialized cap."""
        ids = self.pending
        temporary = {}
        for j in range(0, len(ids), BATCH):
            chunk = ids[j : j + BATCH]
            temporary.update(
                zip(chunk, batch([self.records[i] for i in chunk], encode, pad=True))
            )
        if writeback:
            for i in ids:
                if self.size + BLOCK > self.limit:
                    break
                self.keys[i] = temporary[i].tobytes()
        return np.stack(
            [
                temporary[i]
                if i in temporary
                else np.frombuffer(self.keys[i], dtype=DTYPE)
                for i in self.records
            ]
        )

    def dump(self):
        b = io.BytesIO()
        b.write(COUNT_FIELD.pack(self.n))
        for i, r in self.records.items():
            b.write(SLOT_ID.pack(i, int(i in self.keys)))
            b.write(r)
            if i in self.keys:
                b.write(self.keys[i])
        assert b.tell() == self.size <= self.limit
        return b.getvalue()

    @classmethod
    def restore(cls, data, limit=CAPACITY):
        if len(data) > limit:
            raise ValueError("over budget")
        f = io.BytesIO(data)
        out = cls(limit)
        out.n = COUNT_FIELD.unpack(exact(f, 4))[0]
        previous = -1
        for expected in spread(out.n, COUNT):
            i, flag = SLOT_ID.unpack(exact(f, SLOT_ID.size))
            h = exact(f, 8)
            t, n = HEADER.unpack(h)
            if i != expected or flag > 1 or not 0 < n <= SLOT - 8 or t <= previous:
                raise ValueError("invalid record")
            previous = t
            out.records[i] = h + exact(f, n)
            if flag:
                v = exact(f, BLOCK)
                if not np.isfinite(np.frombuffer(v, dtype=DTYPE)).all():
                    raise ValueError("invalid key")
                out.keys[i] = v
        if f.read(1):
            raise ValueError("unused bytes")
        return out
