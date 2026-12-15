"""Fully keyed W32 stream with no delayed commitments."""

from script_core.packet_key8 import ROOM, fit, quantize
from script_core.pooled_key8 import HEADER, LIMIT
from script_core.recent_key8 import RecentKey8


class EagerTail(RecentKey8):
    def __init__(self):
        super().__init__(32)

    def arrive(self, packet, vector):
        if self.n == 2**32 - 1 or HEADER.unpack_from(packet)[0] // 1000 != self.n:
            raise ValueError("invalid arrival")
        value = fit(packet, ROOM) + quantize(vector).tobytes()
        # Only a record currently present or this new record can be selected.
        if self.n >= 192:
            wanted = self.sites(self.n + 1)
            drop = self.entries.keys() - set(wanted)
            if len(drop) != 1 or wanted[-1] != self.n:
                raise RuntimeError("invalid eviction")
            del self.entries[drop.pop()]
        self.entries[self.n] = value
        self.n += 1
        if self.size > LIMIT:
            raise RuntimeError("memory overflow")
        return value
