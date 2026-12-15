"""On pressure, encode four pending JPEGs without using the time of the next query."""

from script_core.equal_bytes import SMALL
from script_core.pooled_key8 import COUNT, HEADER, LIMIT, spread, valid_packet
from script_core.recent_key8 import RecentKey8


def promoted(j, w):
    # First instant that frame j leaves the FIFO tail, assuming the stream continues.
    cap = COUNT - w
    step = 1 << (j // cap).bit_length()
    if j % step == 0:
        return True
    if j % step != step // 2:
        return False
    return j in spread(j + 1, cap)


def choose_area(pending, now, w):
    def priority(i):
        size, long_lived = pending[i]
        remaining = w + i - now
        assert long_lived or remaining > 0
        return (long_lived, size if long_lived else max(size - SMALL, 0) * remaining, i)

    return sorted(pending, key=priority, reverse=True)[:4]


def priority(j, size, promote, mode):
    if mode == "oldest":
        return (-j,)
    if mode == "newest":
        return (j,)
    if mode == "largest":
        return (size, j)
    if mode == "longest":
        return (promote, size, j)
    raise ValueError("unknown encoding order")


def select(pending, mode):
    return sorted(pending, key=lambda j: priority(j, *pending[j], mode), reverse=True)[
        :4
    ]


class DeferredRecent(RecentKey8):
    """Keep exact source packets for pending slots. A full bitmap is already budgeted."""

    def __init__(self, reserve, mode, cap=COUNT):
        super().__init__(reserve)
        if mode != "area":
            priority(0, 1, False, mode)
        self.mode = mode
        if not 1 <= cap <= COUNT:
            raise ValueError("bad pending cap")
        self.cap = cap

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
        pending = set(self.pending)
        lost = len(pending & drop)
        pending.difference_update(drop)
        pending.add(self.n)
        # Work on a shallow copy so failed encoding never mutates the durable state.
        tmp = DeferredRecent(self.reserve, self.mode, self.cap)
        tmp.n = self.n + 1
        tmp.entries = {j: v for j, v in self.entries.items() if j not in drop}
        tmp.entries[self.n] = bytes(packet)
        batches = []
        if tmp.size > LIMIT or len(pending) > self.cap:
            candidates = {
                j: (
                    len(tmp.entries[j]),
                    (j < tmp.n - self.reserve or promoted(j, self.reserve))
                    if self.mode in ("longest", "area")
                    else False,
                )
                for j in pending
            }
            while tmp.size > LIMIT or len(candidates) > self.cap:
                group = (
                    choose_area(candidates, self.n, self.reserve)
                    if self.mode == "area"
                    else select(candidates, self.mode)
                )
                assert group
                batches.append(
                    tmp._commit([(j, tmp.entries[j]) for j in group], encode)
                )
                for j in group:
                    del candidates[j]
        assert tmp.size <= LIMIT and list(tmp.entries) == sites
        self.entries, self.n = tmp.entries, tmp.n
        return batches, lost

    def finish(self, encode):
        if self.n < COUNT:
            raise ValueError("incomplete bank")
        pending = self.pending
        groups = []
        for i in range(0, len(pending), 4):
            groups.append(
                self._commit([(j, self.entries[j]) for j in pending[i : i + 4]], encode)
            )
        assert self.size <= LIMIT and not self.pending
        return groups

    def flush(self, encode):
        return sum(self.finish(encode))

    @classmethod
    def restore(cls, data, reserve, mode, cap=COUNT):
        # The original parser requires <=3 pending records; use the complete bitmap here.
        from script_core.pooled_key8 import BASE, BITMAP, COUNTER, DIM, ROOM, SLOT

        if not BASE <= len(data) <= LIMIT:
            raise ValueError("invalid byte count")
        x = cls(reserve, mode, cap)
        x.n = COUNTER.unpack_from(data)[0]
        mask = int.from_bytes(data[COUNTER.size : BASE], "little")
        assert BASE == COUNTER.size + BITMAP
        sites = x.sites(x.n)
        if mask >> len(sites) or mask.bit_count() > cap:
            raise ValueError("invalid bitmap")
        pos = BASE
        for i, j in enumerate(sites):
            if pos + 8 > len(data):
                raise ValueError("truncated header")
            stamp, size = HEADER.unpack_from(data, pos)
            raw = bool(mask & (1 << i))
            end = pos + 8 + size + (0 if raw else DIM)
            if (
                stamp // 1000 != j
                or not 0 < size <= (SLOT if raw else ROOM) - 8
                or end > len(data)
            ):
                raise ValueError("bad packet")
            if not raw:
                codes = data[end - DIM : end]
                if 128 in codes or (127 not in codes and 129 not in codes):
                    raise ValueError("invalid quantized vector")
            x.entries[j] = bytes(data[pos:end])
            pos = end
        if pos != len(data):
            raise ValueError("trailing bytes")
        return x
