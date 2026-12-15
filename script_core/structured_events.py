"""Bounded per-key current fact and append-only circular change history.

The writer sees integer key, value and completion time only. External event
numbers resolve simultaneous observations. No labels or dictionaries in state.
"""

import hashlib
import struct

META = struct.Struct("<I")
TRACK = struct.Struct("<QI")
OBS = struct.Struct("<IIQ")
SLOTS = 64
HISTORY = 8
WIDTH = TRACK.size + (1 + HISTORY) * OBS.size
SIZE = META.size + SLOTS * WIDTH
POLICIES = ("phase1", "phase2", "phase3", "phase4", "verb", "adaptive")


def code(text):
    value = int.from_bytes(hashlib.sha256(text.encode("utf8")).digest()[:8], "little")
    if not value:
        raise ValueError("empty identifier")
    return value


class Table:
    __slots__ = ("data",)

    def __init__(self, buf=None):
        if buf is not None and len(buf) != SIZE:
            raise ValueError("table size")
        self.data = bytearray(SIZE if buf is None else buf)

    def locate(self, key):
        if key <= 0 or key >= 2**64:
            raise ValueError("bad key")
        oldest = 2**32
        candidate = None
        for i in range(SLOTS):
            off = META.size + i * WIDTH
            ident, count = TRACK.unpack_from(self.data, off)
            if ident == key:
                return off, count, False
            if not ident:
                return off, 0, False
            last = OBS.unpack_from(self.data, off + TRACK.size)[0]
            if last < oldest:
                oldest, candidate = last, off
        return candidate, 0, True

    def records(self, off):
        pos = off + TRACK.size + OBS.size
        return [OBS.unpack_from(self.data, pos + i * OBS.size) for i in range(HISTORY)]

    def at(self, key, ordinal=None):
        off, count, _ = self.locate(key)
        if not count:
            return None
        now = OBS.unpack_from(self.data, off + TRACK.size)
        if ordinal is None or ordinal >= now[0]:
            return now
        return max((r for r in self.records(off) if 0 < r[0] <= ordinal), default=None)

    def push(self, key, verb, time, policy, distance):
        if policy not in POLICIES or not 0 < verb < 2**64 or not 0 <= time < 2**32:
            raise ValueError("observation")
        off, count, evicted = self.locate(key)
        pos = off + TRACK.size
        n = META.unpack_from(self.data)[0] + 1
        if n >= 2**32:
            raise OverflowError("counter")
        commit = count == 0
        phase = (count - 1) % 4 + 1 if count else 0
        if count:
            if time < OBS.unpack_from(self.data, pos)[1]:
                raise ValueError("time")
            history = self.records(off)
            prev = max(history)
            if not prev[0]:
                raise ValueError("missing initial snapshot")
            # A checkpoint already in this group has a local count greater
            # than the previous quartet boundary. Mark spent via count high bit.
            spent = bool(count >> 31)
            count &= 0x7FFFFFFF
            if not spent:
                if policy.startswith("phase"):
                    commit = phase == int(policy[-1])
                elif policy == "verb":
                    commit = verb != prev[2] or phase == 4
                else:
                    commit = distance(prev[2], verb) >= 0.5 or phase == 4
            if phase == 4 and not (spent or commit):
                raise ValueError("uncommitted quartet")
        else:
            self.data[off : off + WIDTH] = bytes(WIDTH)
            spent = False
        if count + 1 >= 2**31:
            raise OverflowError("track")
        flagged = int(phase in (1, 2, 3) and (spent or commit))
        TRACK.pack_into(self.data, off, key, (count + 1) | (flagged << 31))
        OBS.pack_into(self.data, pos, n, time, verb)
        if commit:
            j = 0 if not count else (1 + (count - 1) // 4) % HISTORY
            OBS.pack_into(self.data, pos + (1 + j) * OBS.size, n, time, verb)
        META.pack_into(self.data, 0, n)
        return n, phase, commit, evicted
