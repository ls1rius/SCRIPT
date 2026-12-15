"""Reserve every CLIP key in the byte budget before admitting image packets."""

import io

from PIL import Image

from script_core.live_index import COUNT_FIELD, SLOT_ID, LiveIndex, valid_packet
from script_core.long_memory import CAPACITY, COUNT, SLOT
from script_core.online_retention import spread
from script_core.sealed_index import BLOCK, HEADER, decode

POOL = CAPACITY - COUNT_FIELD.size - COUNT * (SLOT_ID.size + BLOCK)
FLOOR = 8192
STATIC = POOL // COUNT
assert FLOOR < STATIC < SLOT


def budget(retained, *, bookkeeping=0):
    """Lengths after eviction and before admission, including packet header."""
    if not len(retained) < COUNT or any(n < 9 or n > SLOT for n in retained):
        raise ValueError("invalid packet lengths")
    if not 0 <= bookkeeping <= POOL - COUNT * FLOOR:
        raise ValueError("invalid overhead")
    remaining = (
        POOL - bookkeeping - COUNT * FLOOR - sum(max(0, n - FLOOR) for n in retained)
    )
    if remaining < 0:
        raise ValueError("state exceeds reserved budget")
    return min(SLOT, FLOOR + remaining)


def fit(packet, cap):
    """Operate only on the incoming packet. No codec state survives."""
    valid_packet(packet)
    if not 4096 <= cap <= SLOT:
        raise ValueError("bad admission limit")
    if len(packet) <= cap:
        return packet
    stamp, _ = HEADER.unpack_from(packet)
    image = decode(packet[HEADER.size :])
    for divisor in (1, 2, 4, 8, 16, 32, 64, 128, 512):
        view = image
        if divisor > 1:
            view = image.resize(
                tuple(max(1, n // divisor) for n in image.size), Image.Resampling.BOX
            ).resize(image.size, Image.Resampling.BILINEAR)
        for quality in (90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 1):
            stream = io.BytesIO()
            view.save(stream, "JPEG", quality=quality, subsampling=2, optimize=True)
            data = stream.getvalue()
            if HEADER.size + len(data) <= cap:
                return HEADER.pack(stamp, len(data)) + data
    raise RuntimeError("even a constant JPEG could not be encoded")


class ReservedIndex(LiveIndex):
    def __init__(self, limit=CAPACITY):
        if limit != CAPACITY:
            raise ValueError("requires the nominal capacity")
        super().__init__(limit)

    def push(self, packet, encode, *, allowance=48, policy="durable"):
        if packet is not None:
            want = set(spread(self.n + 1, COUNT))
            lengths = [len(p) for i, p in self.records.items() if i in want]
            packet = fit(packet, budget(lengths))
        count, drop = super().push(packet, encode, allowance=allowance, policy=policy)
        assert drop == 0 and self.size + len(self.pending) * BLOCK <= self.limit
        return count, drop

    @classmethod
    def restore(cls, data, limit=CAPACITY):
        state = super().restore(data, limit)
        if (
            sum(max(len(p), FLOOR) - FLOOR for p in state.records.values())
            > POOL - COUNT * FLOOR
        ):
            raise ValueError("state exceeds reservation")
        return state
