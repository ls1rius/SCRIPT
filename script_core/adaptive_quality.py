"""Causal allocation of 64 removable higher-fidelity alternatives for a 192-key store."""

import hashlib

import numpy as np

from script_core.online_retention import spread
from script_core.packet_key8 import DIM, HEADER
from script_core.packet_stream import COUNTER
from script_core.quality_codec import EXTRA, LENGTH, LOW, rgb

N = 192
MASK = 24
K = 64
WIDTH = LOW + DIM
LIMIT = 4 + MASK + N * WIDTH + K * EXTRA
assert LIMIT == 1048476 and LIMIT <= 2**20


def priority(i, code, prior):
    if prior is None:
        return int.from_bytes(
            hashlib.sha256(f"quality-v1/{i}".encode()).digest(), "big"
        )
    k = np.frombuffer(code, dtype=np.int8).astype(float)
    return float(k @ prior / np.linalg.norm(k))


def validate(low, code, high):
    if len(low) != LOW or len(code) != DIM or len(high) != EXTRA:
        raise ValueError("bad record size")
    n = HEADER.unpack_from(low)[1]
    m = LENGTH.unpack_from(high)[0]
    if (
        not 0 < n <= LOW - 8
        or not 0 < m <= EXTRA - 4
        or any(low[8 + n :])
        or any(high[4 + m :])
    ):
        raise ValueError("payload size or padding")
    c = np.frombuffer(code, dtype=np.int8)
    if c.min() < -127 or np.abs(c).max() != 127:
        raise ValueError("invalid key")


class AdaptiveBank:
    """The score parameters are shared. Only n, base and extra depend on past inputs."""

    __slots__ = ("base", "extra", "n", "prior")

    def __init__(self, prior):
        if prior is not None and (
            prior.shape != (DIM,) or not np.isfinite(prior).all()
        ):
            raise ValueError("bad shared prior")
        self.prior = prior
        self.n = 0
        self.base = {}
        self.extra = {}

    @property
    def size(self):
        return 4 + MASK + len(self.base) * WIDTH + len(self.extra) * EXTRA

    def push(self, low=None, code=None, high=None):
        i = self.n
        if i >= 2**32 - 1:
            raise OverflowError("counter overflow")
        sites = spread(i + 1, N)
        if sites[-1] != i:
            if any(v is not None for v in (low, code, high)):
                raise ValueError("unexpected input")
            self.n += 1
            return False
        if low is None or code is None or high is None:
            raise ValueError("missing admitted packet")
        validate(low, code, high)
        if (
            self.base
            and HEADER.unpack_from(low)[0]
            <= HEADER.unpack_from(self.base[next(reversed(self.base))])[0]
        ):
            raise ValueError("timestamp order")
        drop = self.base.keys() - set(sites)
        for j in drop:
            del self.base[j]
            self.extra.pop(j, None)
        # No historical score array or high-resolution candidate list is carried over.
        lose = None
        if len(self.extra) == K:
            losers = [
                (priority(j, self.base[j][-DIM:], self.prior), -j) for j in self.extra
            ]
            lose = -min(losers + [(priority(i, code, self.prior), -i)])[1]
        if lose is not None and lose != i:
            del self.extra[lose]
        self.base[i] = bytes(low) + bytes(code)
        if lose != i:
            self.extra[i] = bytes(high)
        self.n += 1
        assert (
            list(self.base) == sites
            and len(self.extra) == min(self.n, K)
            and self.size <= LIMIT
        )
        return True

    def dump(self):
        flags = sum(1 << i for i, j in enumerate(self.base) if j in self.extra)
        data = (
            COUNTER.pack(self.n)
            + flags.to_bytes(MASK, "little")
            + b"".join(self.base.values())
            + b"".join(self.extra[j] for j in self.base if j in self.extra)
        )
        assert len(data) == self.size
        return data

    @classmethod
    def restore(cls, data, prior=None):
        if not 4 + MASK <= len(data) <= LIMIT:
            raise ValueError("bad length")
        obj = cls(prior)
        obj.n = COUNTER.unpack_from(data)[0]
        sites = spread(obj.n, N)
        flags = int.from_bytes(data[4 : 4 + MASK], "little")
        if flags >> len(sites) or flags.bit_count() != min(obj.n, K):
            raise ValueError("bad flags")
        start = 4 + MASK
        ext = start + len(sites) * WIDTH
        if ext + EXTRA * flags.bit_count() != len(data):
            raise ValueError("truncated bank")
        last = -1
        for i, j in enumerate(sites):
            v = bytes(data[start : start + WIDTH])
            start += WIDTH
            stamp, n = HEADER.unpack_from(v)
            if stamp <= last or not 0 < n <= LOW - 8 or any(v[8 + n : LOW]):
                raise ValueError("bad low image")
            c = np.frombuffer(v[-DIM:], dtype=np.int8)
            if c.min() < -127 or np.abs(c).max() != 127:
                raise ValueError("bad key")
            last = stamp
            obj.base[j] = v
            if flags >> i & 1:
                high = bytes(data[ext : ext + EXTRA])
                validate(v[:LOW], v[LOW:], high)
                obj.extra[j] = high
                ext += EXTRA
        return obj

    def times(self):
        return [HEADER.unpack_from(v)[0] / 1000 for v in self.base.values()]

    def matrix(self):
        return np.frombuffer(
            b"".join(x[-DIM:] for x in self.base.values()), dtype=np.int8
        ).reshape(-1, DIM)

    def image(self, i):
        if i < 0 or i >= len(self.base):
            raise IndexError(i)
        k = list(self.base)[i]
        return (
            rgb(self.extra[k], extra=True)
            if k in self.extra
            else rgb(self.base[k][:LOW])
        )


class UniformBank:
    """Fixed 4693-byte image records plus keys, for the uniform codec comparison."""

    @classmethod
    def restore(cls, data):
        from script_core.packet_key8 import Key8

        obj = cls()
        obj.bank = Key8.restore(data)
        return obj

    def times(self):
        return self.bank.times()

    def matrix(self):
        return self.bank.matrix()

    def image(self, i):
        from script_core.packet_key8 import ROOM, SMALL

        if i < 0 or i >= min(N, self.bank.n):
            raise IndexError(i)
        p = 4 + SMALL * i
        return rgb(self.bank.storage[p : p + ROOM])
