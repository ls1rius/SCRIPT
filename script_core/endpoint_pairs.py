"""Matched endpoint co-retention with no access to discarded observations."""

import math
import struct
from functools import lru_cache

from script_core.live_index import valid_packet
from script_core.online_retention import spread
from script_core.reserved_index import fit
from script_core.sealed_index import HEADER, SLOT

HEAD = struct.Struct("<IdB")
ROOM = 5000
OFFSET = HEAD.size + 192 * ROOM
SIZE = OFFSET + 5 * SLOT
ARMS = ("P0", "P1", "S0", "S1")
assert SIZE <= 2**20


@lru_cache(maxsize=1)
def admission(block):
    # Function of arrival counter and capacity only.
    now = spread(block + 1, 96)
    if block not in now:
        return None
    if block < 96:
        return block
    old = spread(block, 96)
    (dropped,) = set(old) - set(now)
    return old.index(dropped)


def packet_at(buf, offset, width):
    n = 8 + HEADER.unpack_from(buf, offset)[1]
    if not 8 < n <= width:
        raise ValueError("corrupt slot")
    return bytes(buf[offset : offset + n])


def stamp(packet):
    return HEADER.unpack_from(packet)[0]


class Endpoints:
    __slots__ = ("data",)

    def __init__(self, mode):
        self.data = bytearray(SIZE)
        HEAD.pack_into(self.data, 0, 0, -math.inf, ARMS.index(mode))

    def temp(self, j):
        return packet_at(self.data, OFFSET + j * SLOT, SLOT)

    def put(self, j, p):
        pos = OFFSET + j * SLOT
        self.data[pos : pos + SLOT] = p.ljust(SLOT, b"\0")

    def entries(self):
        n = HEAD.unpack_from(self.data)[0]
        return [
            packet_at(self.data, HEAD.size + i * ROOM, ROOM)
            for i in range(2 * min(96, n // 18))
        ]

    def push(self, p, score):
        valid_packet(p)
        n, best, m = HEAD.unpack_from(self.data)
        if n == 2**32 - 1 or (n and stamp(p) <= stamp(self.temp((n - 1) % 3))):
            raise ValueError("clock")
        half = n // 9 % 2
        step = n % 9
        loc = admission(n // 18)
        if step == 0:
            best = -math.inf
        if step >= 3 and loc is not None:
            seq = [self.temp(j % 3) for j in range(n - 3, n)] + [p]
            z = float(score(seq))
            if not math.isfinite(z):
                raise ValueError("nonfinite score")
            if z > best:
                if m < 2 and half == m:
                    self.put(3, seq[0])
                    self.put(4, p)
                if m >= 2:
                    self.put(3 + half, seq[0] if m == 2 else p)
                best = z
        if n % 18 == 17 and loc is not None:
            new = b"".join(fit(self.temp(j), ROOM).ljust(ROOM, b"\0") for j in (3, 4))
            if n // 18 >= 96:
                base = HEAD.size + 2 * ROOM * loc
                self.data[base : OFFSET - 2 * ROOM] = self.data[
                    base + 2 * ROOM : OFFSET
                ]
            pos = HEAD.size + 2 * ROOM * min(95, n // 18)
            self.data[pos : pos + 2 * ROOM] = new
            self.data[OFFSET + 3 * SLOT :] = bytes(2 * SLOT)
        self.put(n % 3, p)
        HEAD.pack_into(self.data, 0, n + 1, best, m)

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        n, best, m = HEAD.unpack_from(buf)
        if m >= len(ARMS):
            raise ValueError("mode")
        b = cls(ARMS[m])
        b.data[:] = buf
        ring = [stamp(b.temp(j % 3)) for j in range(max(0, n - 3), n)]
        stamps = list(map(stamp, b.entries()))
        if ring != sorted(set(ring)) or stamps != sorted(set(stamps)):
            raise ValueError("order")
        phase = (n - 1) % 18
        active = n > 0 and admission((n - 1) // 18) is not None
        if not (
            math.isfinite(best) if active and phase % 9 >= 3 else best == -math.inf
        ):
            raise ValueError("running maximum")
        if active and phase < 17:
            for j in range(2):
                half = m if m < 2 else j
                if phase >= half * 9 + 3 and stamp(b.temp(3 + j)) > ring[-1]:
                    raise ValueError("staging")
        return b
