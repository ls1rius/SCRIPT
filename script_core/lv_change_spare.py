"""Retain two old-field witnesses that did not fit in the main transition pairs."""

import struct
from script_core.lv_change_lazy import Lazy, BYTES, SIZE, HEADER, TINY, SCRATCH, FULL
from script_core.lv_journal import CAP


class Spare(Lazy):
    __slots__ = ("spare",)

    def __init__(self, source, book, mode):
        if mode not in ("S", "X"):
            raise ValueError("mode")
        super().__init__(source, book)
        self.log[:4] = b"A" + mode.encode() + b"0J"
        self.spare = bytearray(2 * TINY)

    def slot(self, j):
        if SCRATCH + 3 <= j < SCRATCH + 5:
            i = (j - SCRATCH - 3) * TINY
            return memoryview(self.spare)[i : i + TINY]
        return super().slot(j)

    def active_slots(self):
        yield from super().active_slots()
        for j in range(SCRATCH + 3, SCRATCH + 5):
            if HEADER.unpack_from(self.slot(j), 4)[1]:
                yield j

    def spare_ids(self):
        order = [
            SCRATCH + 3 + int(chr(self.log[2])),
            SCRATCH + 4 - int(chr(self.log[2])),
        ]
        return [
            self.ordinal(j) for j in order if HEADER.unpack_from(self.slot(j), 4)[1]
        ]

    def push(self, packet, key, matrix):
        n = self.header[2]
        prev = self.at(n - 1) if n else None
        # A switch needs a previous contrary raw label, so copy at most three
        # scratch images only on prefixes with multiple potential switches.
        possible = [
            j
            for j in (2, 3, 4)
            if prev and prev[6 + j] and prev[1 + j] and prev[1 + j] != prev[6 + j]
        ]
        snapshots = (
            {j: bytes(self.slot(SCRATCH + j - 2)) for j in possible}
            if len(possible) > 1
            else {}
        )
        super().push(packet, key, matrix)
        if not snapshots:
            return 0
        row = self.at(n)
        changed = [j for j in possible if row[6 + j] and row[6 + j] != prev[6 + j]]
        if len(changed) < 2:
            return 0
        left = next(
            self.ordinal(j)
            for j in range(FULL, self.used(), 2)
            if self.ordinal(j + 1) == n
        )
        primary = next(
            buf
            for buf in snapshots.values()
            if struct.unpack_from("<I", buf)[0] == left
        )
        added = 0
        for j in changed:
            v = prev[6 + j]
            supported = False
            for t in range(n - 1, max(0, n + 1 - CAP), -1):
                obs = self.at(t)
                if obs[-1] or obs[6 + j] != v or t < left:
                    break
                if left in (t, t - 1) and obs[1 + j] == self.at(t - 1)[1 + j] == v:
                    supported = True
                    break
            if supported:
                continue
            target = int(chr(self.log[2]))
            self.slot(SCRATCH + 3 + target)[:] = (
                snapshots[j] if chr(self.log[1]) == "S" else primary
            )
            self.log[2] = ord(str(1 - target))
            added += 1
        return added

    def encode(self):
        return super().encode() + bytes(self.spare)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE or b[:4] not in (b"AS0J", b"AS1J", b"AX0J", b"AX1J"):
            raise ValueError("format")
        obj = super().restore(b"LC1J" + b[4:BYTES])
        obj.log[:4] = b[:4]
        obj.spare = bytearray(b[BYTES:])
        if any(i >= obj.header[2] for i in obj.spare_ids()):
            raise ValueError("ordinal")
        return obj
