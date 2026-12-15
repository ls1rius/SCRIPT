"""Spend slack only if every still-possible retained prefix keeps its nominal reserve."""

from bisect import bisect_left
from itertools import accumulate

import numpy as np

from script_core.adaptive_quality import DIM, HEADER, N, priority
from script_core.live_index import valid_packet
from script_core.nested_memory import rank
from script_core.online_retention import spread
from script_core.packet_key8 import SMALL, decode, quantize
from script_core.packet_stream import COUNTER
from script_core.quality_codec import EXTRA, LENGTH, larger, rgb

LIMIT = 2**20
SPARE = LIMIT - 4 - N * SMALL
assert SPARE == 60


def cap(lengths, insert):
    """Dropping any suffix must leave room for 5461 bytes per future replacement."""
    if not 0 <= insert <= len(lengths) or len(lengths) >= N:
        raise ValueError("bad insertion")
    credits = list(accumulate((SMALL - v for v in lengths), initial=SPARE))
    if min(credits) < 0:
        raise ValueError("unsafe existing prefix")
    return SMALL + min(credits[insert:])


def valid_code(code):
    x = np.frombuffer(code, dtype=np.int8)
    if len(code) != DIM or x.min() < -127 or np.abs(x).max() != 127:
        raise ValueError("invalid key")


class CreditBank:
    __slots__ = ("n", "prior", "records")

    def __init__(self, prior):
        if prior is not None and (
            prior.shape != (DIM,) or not np.isfinite(prior).all()
        ):
            raise ValueError("bad prior")
        self.n = 0
        self.records = {}
        self.prior = prior

    def admit(self, stamp, code, normal, enhanced):
        """Call for admitted observations only. All inputs belong to arrival n."""
        i = self.n
        if i >= 2**32 - 1:
            raise OverflowError("counter overflow")
        valid_code(code)
        if not 0 < len(normal) <= SMALL - DIM - 8 or not 0 < len(enhanced) <= EXTRA - 4:
            raise ValueError("invalid alternatives")
        if (
            self.records
            and stamp
            <= HEADER.unpack_from(self.records[next(reversed(self.records))])[0]
        ):
            raise ValueError("time order")
        ordered = sorted(self.records, key=rank)
        removed = None
        if len(ordered) == N:
            removed = ordered.pop()
            if rank(removed) < rank(i):
                raise ValueError("unexpected admission")
        r = bisect_left([rank(j) for j in ordered], rank(i))
        maximum = cap([len(self.records[j]) for j in ordered], r)
        take = enhanced != normal and len(enhanced) + 8 + DIM <= maximum
        if take and self.prior is not None:
            z = priority(i, code, self.prior)
            higher = sum(
                priority(j, self.records[j][-DIM:], self.prior) >= z for j in ordered
            )
            take = higher < (len(ordered) + 3) // 3
        payload = enhanced if take else normal
        record = HEADER.pack(stamp, len(payload)) + payload + code
        if removed is not None:
            del self.records[removed]
        self.records[i] = record
        self.n += 1
        return maximum, take

    def push(self, packet, encode):
        if self.n >= 2**32 - 1:
            raise OverflowError("counter overflow")
        if spread(self.n + 1, N)[-1] != self.n:
            self.n += 1
            return None
        valid_packet(packet)
        image = decode(packet[8:])
        key = quantize(encode(image)).tobytes()
        high, normal = larger(image, packet[8:])
        return self.admit(HEADER.unpack_from(packet)[0], key, normal, high)

    def replay(self, mid, high, code):
        stamp, n = HEADER.unpack_from(mid)
        m = LENGTH.unpack_from(high)[0]
        if not 0 < n <= len(mid) - 8 or not 0 < m <= len(high) - 4:
            raise ValueError("truncated payload")
        return self.admit(stamp, code, mid[8 : 8 + n], high[4 : 4 + m])

    @property
    def size(self):
        return 4 + sum(map(len, self.records.values()))

    def dump(self):
        data = COUNTER.pack(self.n) + b"".join(self.records.values())
        if len(data) > LIMIT:
            raise ValueError("overflow")
        return data

    @classmethod
    def restore(cls, data, prior=None):
        if not 4 <= len(data) <= LIMIT:
            raise ValueError("invalid size")
        x = cls(prior)
        x.n = COUNTER.unpack_from(data)[0]
        pos = 4
        last = -1
        for j in spread(x.n, N):
            if pos + 8 > len(data):
                raise ValueError("missing header")
            t, n = HEADER.unpack_from(data, pos)
            end = pos + 8 + n + DIM
            if not 0 < n <= EXTRA - 4 or end > len(data) or t <= last:
                raise ValueError("invalid image record")
            v = bytes(data[pos:end])
            valid_code(v[-DIM:])
            x.records[j] = v
            pos = end
            last = t
        if pos != len(data):
            raise ValueError("trailing input")
        budget = SPARE
        for j in sorted(x.records, key=rank):
            budget += SMALL - len(x.records[j])
            if budget < 0:
                raise ValueError("unsafe prefix")
        return x

    def times(self):
        return [HEADER.unpack_from(v)[0] / 1000 for v in self.records.values()]

    def matrix(self):
        return np.frombuffer(
            b"".join(v[-DIM:] for v in self.records.values()), dtype=np.int8
        ).reshape(-1, DIM)

    def image(self, i):
        if i < 0 or i >= len(self.records):
            raise IndexError(i)
        return rgb(self.records[list(self.records)[i]][:-DIM])
