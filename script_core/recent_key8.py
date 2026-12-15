"""A full-admission writer with a fixed recent tail and dispersed older slots."""

from script_core.pooled_key8 import (
    COUNT,
    HEADER,
    LIMIT,
    PooledKey8,
    spread,
    valid_packet,
)


class RecentKey8(PooledKey8):
    def __init__(self, reserve):
        if reserve not in (8, 32):
            raise ValueError("unsupported reserve")
        super().__init__()
        self.reserve = reserve

    def sites(self, n):
        before = max(0, n - self.reserve)
        return spread(before, COUNT - self.reserve) + list(range(before, n))

    def push(self, packet, encode):
        if self.n == 2**32 - 1:
            raise OverflowError("stream exhausted")
        if not packet:
            raise ValueError("dense stream required")
        valid_packet(packet)
        if HEADER.unpack_from(packet)[0] // 1000 != self.n:
            raise ValueError("arrival stamp mismatch")
        sites = self.sites(self.n + 1)
        drop = self.entries.keys() - set(sites)
        waiting = self.pending
        assert not drop.intersection(waiting)
        retained = self.size - sum(len(self.entries[j]) for j in drop)
        pressure = retained + len(packet) > LIMIT and len(waiting) < 3
        committed = 0
        if pressure or len(waiting) == 3:
            group = [(j, self.entries[j]) for j in waiting] + [(self.n, packet)]
            committed = self._commit(group, encode)
        else:
            self.entries[self.n] = bytes(packet)
        for j in drop:
            del self.entries[j]
        self.n += 1
        assert list(self.entries) == sites and self.size <= LIMIT
        return committed, pressure

    @classmethod
    def restore(cls, data, reserve):
        # Same serialization. The original parser supplies checked records in time order.
        base = PooledKey8.restore(data)
        x = cls(reserve)
        x.n = base.n
        indices = x.sites(x.n)
        if [HEADER.unpack_from(v)[0] // 1000 for v in base.entries.values()] != indices:
            raise ValueError("wrong policy or timestamps")
        x.entries = dict(zip(indices, base.entries.values()))
        if x.pending and x.pending != indices[-len(x.pending) :]:
            raise ValueError("pending records not a suffix")
        return x
