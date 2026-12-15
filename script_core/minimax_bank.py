"""Fixed byte slots. Only data persists between observations, apart from policy constants."""

from functools import lru_cache

from script_core.early_memory import advance
from script_core.minimax_prefix import readout, sites
from script_core.prefix_bits import BUDGET, COUNT, HEADER, packet, pixels

CAPS = {"G": 8, "Q8": 8, "Q9": 9, "Q11": 11, "F": 14}


@lru_cache(4096)
def plan(tag, n, old):
    # Pure index transition, memoized without any stream-specific visual information.
    return tuple(advance(old, n)) if tag == "G" else sites(n, CAPS[tag])


class Bank:
    __slots__ = ("data", "tag")

    def __init__(self, tag):
        self.tag = tag
        self.data = bytearray(BUDGET)

    @property
    def n(self):
        return COUNT.unpack_from(self.data)[0]

    @property
    def width(self):
        return (BUDGET - COUNT.size) // CAPS[self.tag]

    def entries(self):
        ans = {}
        for pos in range(COUNT.size, BUDGET - self.width + 1, self.width):
            i, t, code = HEADER.unpack_from(self.data, pos)
            if code:
                s, size = divmod(code, BUDGET)
                if (
                    i in ans
                    or i >= self.n
                    or not (0 <= s <= 5 and 0 < size <= self.width - HEADER.size)
                ):
                    raise ValueError("corrupt slot")
                ans[i] = (pos, t, s, size)
        return ans

    def push(self, t, x, cache=None):
        # Optional shared scratch for the *current* input only.
        if cache is None:
            cache = {}
        n = self.n + 1
        old = self.entries()
        wanted = plan(self.tag, n, tuple(sorted(old)))
        for i, (pos, *_) in old.items():
            if i not in wanted:
                self.data[pos : pos + self.width] = bytes(self.width)
        if n - 1 in wanted:
            occupied = {old[i][0] for i in wanted if i != n - 1}
            p = next(
                j
                for j in range(COUNT.size, BUDGET - self.width + 1, self.width)
                if j not in occupied
            )
            for s in range(6):
                if s not in cache:
                    cache[s] = packet(x, s)
                b = cache[s]
                if len(b) + HEADER.size <= self.width:
                    break
            else:
                raise ValueError("cannot fit packet")
            HEADER.pack_into(self.data, p, n - 1, t, s * BUDGET + len(b))
            self.data[p + HEADER.size : p + HEADER.size + len(b)] = b
        COUNT.pack_into(self.data, 0, n)
        return wanted

    def frame(self, item):
        pos, _t, s, size = item
        p = pos + HEADER.size
        return pixels(s, bytes(self.data[p : p + size]))

    def output(self):
        entries = self.entries()
        return [
            (i, entries[i][1], entries[i][2], self.frame(entries[i]))
            for i in readout(tuple(sorted(entries)), self.n)
        ]
