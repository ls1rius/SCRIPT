"""Online history thinning. No persistent scores outside sealed state."""

from script_core.lv_dispute import Dispute, TH, SCRATCH, LIMIT, ORD, CAP


def victim(times, weights):
    if len(times) <= 2:
        return 0
    return min(
        range(1, len(times) - 1),
        key=lambda j: (weights[j], times[j + 1] - times[j - 1], times[j]),
    )


class Span(Dispute):
    __slots__ = ()

    def __init__(self, source, book, mode):
        if mode not in ("S", "W"):
            raise ValueError(mode)
        super().__init__(source, book, "P")
        self.log[1] = ord(mode)

    @classmethod
    def restore(cls, b):
        if b[:4] not in (b"DS1P", b"DW1P"):
            raise ValueError("mode")
        x = super().restore(b"DP1P" + b[4:])
        x.log[1] = b[1]
        return x

    def weight(self, left, i):
        if self.log[1] == ord("S") or left < self.header[2] - CAP:
            return 0
        r = self.at(i)
        pending = {
            j: r[j + 6] for j in range(2, 5) if r[j + 6] and r[j + 6] != r[j + 1]
        }
        total = 0
        while (
            pending and i > 0 and i >= left and i > self.header[2] - CAP and not r[-1]
        ):
            prev = self.at(i - 1)
            for j, b in tuple(pending.items()):
                if prev[j + 1] == r[j + 1] == b:
                    total += int(i - 1 <= left <= i)
                    del pending[j]
                elif prev[j + 6] != b:
                    del pending[j]
            r = prev
            i -= 1
        return total

    def repack(self, buf, commits, old_used):
        width = TH * 2
        size = (len(buf) - SCRATCH) // width
        removed = 0
        if size:
            # Most arrivals require no decision. Only scan capacity on overflow
            # or when the grid may have changed.
            if size >= LIMIT or old_used != len(buf):
                free = sum(b - a for a, b in self.regions())
                slots = max(0, min(LIMIT, (free - SCRATCH) // width))
                while size > slots:
                    offsets = range(SCRATCH, len(buf), width)
                    times = [ORD.unpack_from(buf, p + TH)[0] for p in offsets]
                    weights = [
                        self.weight(ORD.unpack_from(buf, p)[0], i)
                        for p, i in zip(offsets, times)
                    ]
                    p = offsets[victim(times, weights)]
                    del buf[p : p + width]
                    removed += 1
                    size -= 1
        free, other = super().repack(buf, commits, old_used)
        return free, removed + other
