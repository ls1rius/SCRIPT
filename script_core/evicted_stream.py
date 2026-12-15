"""Online serialized history for fixed-size K slots. No persistent side table."""

import numpy as np
from script_core.packet_key8 import Key8, HEADER, ROOM, SMALL
from script_core.packet_stream import COUNTER
from script_core.online_retention import spread
from script_core.nested_memory import rank
from script_core.slot_notes import region
from script_core.stream_merge import admit

RECORD = 100


def read_history(data):
    raw = b"".join(data[region(data, j)] for j in range(192))
    if len(raw) < 4:
        if any(raw):
            raise ValueError("short count")
        return b""
    end = 4 + RECORD * COUNTER.unpack_from(raw)[0]
    if end > len(raw) or any(raw[end:]):
        raise ValueError("bad history length")
    return raw[4:end]


def pack_history(data, history):
    parts = [region(data, j) for j in range(192)]
    free = sum(s.stop - s.start for s in parts)
    keep = max(0, min(len(history) // RECORD, (free - 4) // RECORD))
    blob = (COUNTER.pack(keep) + history[len(history) - keep * RECORD :])[:free].ljust(
        free, b"\0"
    )
    start = 0
    for s in parts:
        end = start + s.stop - s.start
        data[s] = blob[start:end]
        start = end
    return len(history) // RECORD - keep


class HistoryWriter:
    __slots__ = ("storage",)

    def __init__(self):
        self.storage = Key8().storage

    @property
    def n(self):
        return COUNTER.unpack_from(self.storage)[0]

    @classmethod
    def restore(cls, data):
        state = cls()
        if len(data) != len(state.storage):
            raise ValueError("size")
        state.storage[:] = data
        clean = bytearray(data)
        if state.n >= 192:
            records = read_history(data)
            for j in range(192):
                s = region(data, j)
                clean[s] = bytes(s.stop - s.start)
            live = {HEADER.unpack_from(data, 4 + j * SMALL)[0] for j in range(192)}
            past = {
                COUNTER.unpack_from(records, j)[0]
                for j in range(0, len(records), RECORD)
            }
            if (
                len(past) != len(records) // RECORD
                or past & live
                or len(past) > state.n - 192
            ):
                raise ValueError("invalid history time")
        Key8.restore(bytes(clean))
        return state

    def push(self, incoming):
        """Supply a fitted Key8 slot on an admitted step, otherwise None."""
        n = self.n
        data = self.storage
        if n >= 2**32 - 1:
            raise OverflowError("counter")
        if (incoming is not None) != admit(n):
            raise ValueError("admission")
        dropped = 0
        if incoming is not None:
            if len(incoming) != SMALL:
                raise ValueError("slot")
            stamp, length = HEADER.unpack_from(incoming)
            Key8.verify_record(incoming, 0, SMALL, length)
            if (
                n
                and HEADER.unpack_from(data, 4 + (min(n, 192) - 1) * SMALL)[0] >= stamp
            ):
                raise ValueError("timestamps")
            if n < 192:
                data[4 + n * SMALL : 4 + (n + 1) * SMALL] = incoming
            else:
                sites = spread(n, 192)
                victim = max(range(192), key=lambda j: rank(sites[j]))
                at = 4 + victim * SMALL
                key = np.frombuffer(
                    data, dtype=np.int8, count=SMALL - ROOM, offset=at + ROOM
                )
                record = bytes(data[at : at + 4]) + np.packbits(key >= 0).tobytes()
                history = read_history(data) + record
                memoryview(data)[at:-SMALL] = memoryview(data)[at + SMALL :]
                data[-SMALL:] = incoming
                dropped = pack_history(data, history)
        COUNTER.pack_into(data, 0, n + 1)
        return dropped
