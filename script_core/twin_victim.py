"""Three causal eviction rules under a shared per-prefix admission schedule."""

import hashlib, struct
from script_core.twin_edge import Edge, SIZE as CORE, WIDTH, start

SHADOW = struct.Struct("<c8H")
SIZE = CORE + SHADOW.size
ARMS = "PTR"
assert SIZE <= 2**20


def random_victim(g, sites):
    if len(sites) != 8:
        raise ValueError("victim")
    order = sorted(range(8), key=lambda i: sites[i])
    word = hashlib.sha256(("victim-v1/" + str(g)).encode()).digest()
    return order[int.from_bytes(word, "big") % 8]


def dispersed(sites, new):
    def objective(i):
        times = [0] + sorted(t for j, t in enumerate(sites) if j != i) + [new]
        return sum((y - x) ** 2 for x, y in zip(times, times[1:])), -sites[i]

    return min(range(8), key=objective)


class Matched(Edge):
    __slots__ = ("shadow",)

    def __init__(self, mode):
        if mode not in tuple(ARMS):
            raise ValueError("policy")
        super().__init__("P")
        self.shadow = SHADOW.pack(mode.encode(), *([0] * 8))

    def encode(self):
        return bytes(self.data) + self.shadow

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        mode, *scores = SHADOW.unpack_from(buf, CORE)
        obj = cls(mode.decode())
        obj.data = Edge.restore(buf[:CORE]).data
        if (
            obj.header[0] != b"P"
            or max(scores) > 768
            or scores != sorted(scores, reverse=True)
        ):
            raise ValueError("header")
        obj.shadow = bytes(buf[CORE:])
        return obj

    def _commit(self, g):
        mode, *scores = SHADOW.unpack(self.shadow)
        mode = mode.decode()
        new, _, score, _ = self.info(8)
        if g >= 8 and score <= scores[-1]:
            return 0
        self.shadow = SHADOW.pack(
            mode.encode(), *sorted(scores + [score], reverse=True)[:8]
        )
        if mode == "P" or g < 8:
            changed = super()._commit(g)
            assert changed == 1
            return changed
        sites = [self.info(i)[0] for i in range(8)]
        idx = dispersed(sites, new) if mode == "T" else random_victim(g, sites)
        self.data[start(idx) : start(idx + 1)] = memoryview(self.data)[
            start(8) : start(9)
        ]
        return 1
