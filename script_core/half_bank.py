"""Store the first-half policy using the same fixed slot format as minimax_bank."""

from script_core.half_gap import advance
from script_core.minimax_bank import Bank
from script_core.prefix_bits import BUDGET, COUNT, HEADER, packet


class HalfBank(Bank):
    __slots__ = ()

    def __init__(self, m):
        if m not in (1, 2, 3):
            raise ValueError("expected one to three pending slots")
        super().__init__(m)

    @property
    def width(self):
        return (BUDGET - COUNT.size) // (8 + self.tag)

    def push(self, t, x, cache=None):
        if cache is None:
            cache = {}
        n = self.n + 1
        old = self.entries()
        ids = advance(tuple(old), n, 8, self.tag)
        for i in old.keys() - set(ids):
            p = old[i][0]
            self.data[p : p + self.width] = bytes(self.width)
        if n - 1 in ids:
            busy = {old[i][0] for i in ids if i != n - 1}
            pos = next(
                p
                for p in range(COUNT.size, BUDGET - self.width + 1, self.width)
                if p not in busy
            )
            for s in range(6):
                if s not in cache:
                    cache[s] = packet(x, s)
                blob = cache[s]
                if len(blob) + HEADER.size <= self.width:
                    break
            else:
                raise ValueError("invalid packet length")
            HEADER.pack_into(self.data, pos, n - 1, t, s * BUDGET + len(blob))
            p = pos + HEADER.size
            self.data[p : p + len(blob)] = blob
        COUNT.pack_into(self.data, 0, n)
        return ids

    def output(self):
        e = self.entries()
        h = (self.n + 1) // 2
        return [(i, e[i][1], e[i][2], self.frame(e[i])) for i in sorted(e) if i < h]
