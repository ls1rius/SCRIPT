"""Thumbnail eviction accounting for support already available at a queried time."""

from script_core.twin_thumbs import Thumbs, COUNT, HEAD, STRIDE, CORE, CAP, BLOCK

ARMS = ("AE", "AW")


class AsOf(Thumbs):
    __slots__ = ()

    def __init__(self, source, arm, book, model):
        if arm not in ARMS:
            raise ValueError("policy")
        super().__init__(source, "AV", book, model)
        self.extra[:2] = arm.encode()

    @classmethod
    def restore(cls, b):
        arm = bytes(b[CORE : CORE + 2])
        if arm.decode() not in ARMS:
            raise ValueError("policy")
        obj = super().restore(b[:CORE] + b"AV" + b[CORE + 2 :])
        obj.extra[:2] = arm
        return obj

    def commit(self):
        arm, g = self.header
        n = self.core.header[5]
        lo = g * BLOCK
        assert 1 <= n - lo <= BLOCK
        winner = next((i for i in range(lo, n) if self.core.at(i)[3] == 1), lo)
        dest = g
        if g >= COUNT:
            sites = sorted((self.ordinal(j), j) for j in range(COUNT))
            positions = [i for i, j in sites] + [winner]
            version = [
                i - self.core.at(i)[3] + 1 if i >= n - CAP else -1 for i in positions
            ]

            def cost(k):
                i = positions[k]
                before = positions[k - 1] // BLOCK if k else 0
                after = positions[k + 1]
                gap = (i // BLOCK - before) * (after // BLOCK - i // BLOCK)
                if version[k] < 0 or (k and version[k] == version[k - 1]):
                    price = 0
                elif arm == "AE":
                    price = 1 if version[k] == version[k + 1] else 2
                else:
                    price = (
                        next(
                            (t for t in range(i + 1, after) if self.core.at(t)[3] == 1),
                            after,
                        )
                        - i
                    )
                return price, gap, -i

            dest = sites[min(range(COUNT), key=cost)][1]
        self.buf(dest)[:] = self.buf(COUNT + winner % BLOCK)
        self.extra[HEAD.size + COUNT * STRIDE :] = bytes(BLOCK * STRIDE)
        HEAD.pack_into(self.extra, 0, arm.encode(), g + 1)
