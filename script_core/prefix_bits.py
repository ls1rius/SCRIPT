"""A 1 MiB online bank with nested RGB bins and a bounded reconstruction error."""

import math

import numpy as np

from script_core.early_memory import demand, spread
from script_core.lossless_prefix import green
from script_core.twin_pool import COUNT, HEADER, SHAPE, decode, encode

BUDGET = 1 << 20
SLOTS = 14
LIMIT = (BUDGET - COUNT.size) // SLOTS - HEADER.size
RAW = math.prod(SHAPE) * 3 // 8
assert RAW <= LIMIT


def packet(original, shift=0):
    if not 0 <= shift <= 5 or original.dtype != np.uint8 or original.shape != SHAPE:
        raise ValueError("expected RGB8 and shift 0..5")
    top = original >> shift
    if shift == 5:
        return np.packbits(
            ((top.reshape(-1, 1) >> np.array([2, 1, 0], np.uint8)) & 1)
        ).tobytes()
    return encode(green(top))


def pixels(shift, blob):
    if shift == 5:
        if len(blob) != RAW:
            raise ValueError("invalid raw length")
        bits = np.unpackbits(np.frombuffer(blob, np.uint8)).reshape(-1, 3)
        top = (bits @ np.array([4, 2, 1], np.uint8)).reshape(SHAPE)
    elif 0 <= shift < 5:
        top = green(decode(blob), True)
        if top.max() >= 256 >> shift:
            raise ValueError("invalid precision")
    else:
        raise ValueError("bad shift")
    return (top << shift) + ((1 << shift) // 2)


def fit(live, pooled):
    """Only reduce packets exceeding a fair share. Old packets cannot regain bits."""
    live = list(live)
    if len(live) > SLOTS:
        raise ValueError("too many slots")
    used = COUNT.size + sum(HEADER.size + len(b) for _, _, _, b in live)
    events = []
    while live and (not pooled or used > BUDGET):
        j = max(range(len(live)), key=lambda k: (len(live[k][3]), -live[k][0]))
        i, t, s, b = live[j]
        if len(b) <= LIMIT:
            break
        assert s < 5
        new = packet(pixels(s, b), s + 1)
        events.append((i, s + 1, len(b), len(new)))
        used += len(new) - len(b)
        live[j] = (i, t, s + 1, new)
    assert used <= BUDGET
    return live, used, events


class BitBank:
    __slots__ = ("data", "pooled")

    def __init__(self, pooled=True):
        self.data = bytearray(BUDGET)
        self.pooled = pooled

    @property
    def n(self):
        return COUNT.unpack_from(self.data)[0]

    def entries(self):
        pos = COUNT.size
        result = []
        for i in sorted(demand(self.n)) if self.n else ():
            j, t, code = HEADER.unpack_from(self.data, pos)
            s, size = divmod(code, BUDGET)
            pos += HEADER.size
            if not (
                i == j and 0 <= s <= 5 and 0 < size <= BUDGET - pos and math.isfinite(t)
            ):
                raise ValueError("bad packet header")
            result.append((i, t, s, bytes(self.data[pos : pos + size])))
            pos += size
        return result

    def push(self, stamp, png):
        """png is packet(current_image) only on admission, generated from this arrival."""
        n = self.n + 1
        target = set(demand(n))
        live = [v for v in self.entries() if v[0] in target]
        if n - 1 in target:
            if not png or not math.isfinite(stamp):
                raise ValueError("missing arrival")
            live.append((n - 1, stamp, 0, png))
        if set(v[0] for v in live) != target:
            raise ValueError("unavailable history")
        live, size, events = fit(live, self.pooled)
        COUNT.pack_into(self.data, 0, n)
        pos = COUNT.size
        for i, t, s, b in live:
            HEADER.pack_into(self.data, pos, i, t, s * BUDGET + len(b))
            pos += HEADER.size
            self.data[pos : pos + len(b)] = b
            pos += len(b)
        self.data[pos:] = bytes(BUDGET - pos)
        assert len(self.data) == BUDGET and pos == size
        return size, events

    def readout(self):
        live = {i: (t, s, b) for i, t, s, b in self.entries()}
        return [
            (i, live[i][0], live[i][1], pixels(*live[i][1:]))
            for i in spread(self.n, 16)[:8]
        ]
