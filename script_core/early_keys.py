"""Eagerly encode only entrants guaranteed to survive a bounded query gap."""

import struct

from script_core.live_index import LiveIndex, batch
from script_core.long_memory import CAPACITY, COUNT
from script_core.online_retention import spread
from script_core.reserved_index import FLOOR, POOL, budget, fit
from script_core.sealed_index import BATCH, BLOCK

GAP = 300
STAMP = struct.Struct("<I")
LIMIT = CAPACITY - STAMP.size


class EarlyKeys:
    def __init__(self):
        self.state = LiveIndex(limit=LIMIT)
        self.last = 0

    @property
    def deadline(self):
        return min(self.last + GAP, 2**32 - 1) if self.last else COUNT

    def push(self, packet, encode, *, early=True):
        x = self.state
        if packet is not None:
            keep = set(spread(x.n + 1, COUNT))
            lengths = [len(p) for i, p in x.records.items() if i in keep]
            packet = fit(packet, budget(lengths, bookkeeping=STAMP.size))
        eager = early and x.n < self.deadline
        cost, drop = x.push(packet, encode, allowance=COUNT if eager else 48)
        assert not drop and x.size + len(x.pending) * BLOCK <= LIMIT
        if eager and packet is not None and len(x.pending) >= BATCH:
            # This is a deterministic set of ordinals, independent of actual stream
            # length, future pixels, and when the next request really arrives.
            survivors = set(spread(self.deadline, COUNT))
            ids = [i for i in x.pending if i in survivors][:BATCH]
            if len(ids) == BATCH:
                vectors = batch([x.records[i] for i in ids], encode)
                for i, row in zip(ids, vectors):
                    x.keys[i] = row.tobytes()
                cost += BATCH
        assert len(x.pending) <= 48
        return cost

    def query(self, encode):
        if self.state.n < COUNT:
            raise ValueError("probe before fill")
        result = self.state.retrieve_keys(encode, writeback=True)
        assert not self.state.pending
        self.last = self.state.n
        return result

    def dump(self):
        return STAMP.pack(self.last) + self.state.dump()

    @classmethod
    def restore(cls, data):
        if len(data) < STAMP.size:
            raise ValueError("incomplete timestamp")
        obj = cls()
        obj.last = STAMP.unpack_from(data)[0]
        x = obj.state = LiveIndex.restore(data[STAMP.size :], limit=LIMIT)
        if obj.last > x.n or 0 < obj.last < COUNT or len(x.pending) > 48:
            raise ValueError("bad probe metadata")
        if (
            sum(max(0, len(p) - FLOOR) for p in x.records.values())
            > POOL - COUNT * FLOOR - STAMP.size
        ):
            raise ValueError("infeasible future keys")
        return obj
