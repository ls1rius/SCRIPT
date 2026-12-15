"""Model-free luma change journal with two causal winners and a scratch image."""

import math, struct
import numpy as np
from script_core.twin_luma import Y, YUV

HEAD = struct.Struct("<4s48sBB?QQ")
EVENT = struct.Struct("<dIBH")
INFO = struct.Struct("<QdI")
CAP = 2048
BASE = HEAD.size + CAP * EVENT.size
WIDTH = INFO.size + YUV
SIZE = BASE + 2 * WIDTH + YUV
assert SIZE <= 320 * 1024


def slot(j):
    return BASE + j * WIDTH


class Luma:
    __slots__ = ("data",)

    def __init__(self, src, hz, offset):
        if (
            not (0 < len(src.encode()) <= 48)
            or "\x00" in src
            or hz not in (2, 4)
            or offset not in range(4 // hz)
        ):
            raise ValueError("config")
        self.data = bytearray(SIZE)
        HEAD.pack_into(self.data, 0, b"LUM1", src.encode(), hz, offset, False, 0, 0)

    @property
    def header(self):
        return HEAD.unpack_from(self.data)

    def at(self, i):
        n = self.header[5]
        if not max(0, n - CAP) <= i < n:
            raise LookupError("expired or future")
        return EVENT.unpack_from(self.data, HEAD.size + i % CAP * EVENT.size)

    def winners(self):
        _, _, hz, _, _, n, _ = self.header
        return [
            INFO.unpack_from(self.data, slot(j))
            for j in range(min(2, (max(n - 1, 0) + hz - 1) // hz))
        ]

    def push(self, t, image):
        magic, src, hz, phase, closed, n, w = self.header
        if (
            closed
            or not math.isfinite(t)
            or t < 0
            or len(image) != YUV
            or n >= 2**64 - 1
        ):
            raise ValueError("arrival")
        x = np.frombuffer(image, np.uint8, Y)
        avg = (int(x.sum()) + Y // 2) // Y
        jump = 0
        length = 1
        if n:
            last, _, _, run = self.at(n - 1)
            if t <= last:
                raise ValueError("time")
            prev = memoryview(self.data)[slot(2) :]
            jump = int(
                np.abs(
                    np.subtract(x, np.frombuffer(prev, np.uint8, Y), dtype=np.int16)
                ).sum()
            )
            if jump < 24 * Y:
                length = min(65535, run + 1)
            i = n - 1
            wins = self.winners()
            j = next((j for j, v in enumerate(wins) if v[0] // hz == i // hz), None)
            if j is None:
                j = (
                    len(wins)
                    if len(wins) < 2
                    else min(range(2), key=lambda k: (wins[k][2], -wins[k][0]))
                )
            if j == len(wins) or jump > wins[j][2]:
                INFO.pack_into(self.data, slot(j), i, last, jump)
                self.data[slot(j) + INFO.size : slot(j + 1)] = prev
                w += 1
        self.data[slot(2) :] = image
        EVENT.pack_into(
            self.data, HEAD.size + n % CAP * EVENT.size, t, jump, avg, length
        )
        HEAD.pack_into(self.data, 0, magic, src, hz, phase, False, n + 1, w)

    def close(self):
        if self.header[4]:
            raise ValueError("sealed")
        HEAD.pack_into(self.data, 0, *self.header[:4], True, *self.header[5:])
        self.data[slot(2) :] = bytes(YUV)

    def read(self):
        if not self.header[4]:
            raise ValueError("open")
        return sorted(
            (r, bytes(self.data[slot(j) + INFO.size : slot(j + 1)]))
            for j, r in enumerate(self.winners())
        )

    def version(self, i=None):
        _, src, hz, phase, _, n, _ = self.header
        if i is None:
            i = n - 1
        stamp, jump, avg, length = self.at(i)
        earliest = max(0, n - CAP)
        start = i - length + 1
        end = next((j for j in range(i + 1, n) if self.at(j)[3] == 1), None)
        sites = [r[0] for r in self.winners()]
        return dict(
            source=src.rstrip(b"\0").decode(),
            hz=hz,
            offset=phase,
            ordinal=i,
            stamp=stamp,
            observed_mean=avg,
            observed_delta=jump,
            inferred_start=start if start >= earliest and length < 65535 else None,
            invalidated_at=end,
            direct=i in sites,
            supports=sorted(j for j in sites if max(start, earliest) <= j <= i),
        )

    @classmethod
    def restore(cls, data):
        if len(data) != SIZE:
            raise ValueError("size")
        magic, src, hz, phase, sealed, n, w = HEAD.unpack_from(data)
        s = cls(src.rstrip(b"\0").decode(), hz, phase)
        s.data[:] = data
        wins = s.winners()
        if (
            magic != b"LUM1"
            or not len(wins) <= w <= max(n - 1, 0)
            or (sealed and any(data[slot(2) :]))
        ):
            raise ValueError("header")
        if len(set(r[0] // hz for r in wins)) != len(wins):
            raise ValueError("blocks")
        for i, t, jump in wins:
            if i + 1 >= n or jump > 255 * Y or not math.isfinite(t):
                raise ValueError("record")
            if i >= n - CAP and (s.at(i)[0] != t or s.at(i + 1)[1] != jump):
                raise ValueError("link")
        return s
