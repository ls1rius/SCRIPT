"""Query-blind image memory with local appearance histories and provisional links."""

import struct
import numpy as np
from PIL import Image
from script_core.online_retention import spread
from script_core.long_memory import encode
from script_core.packet_key8 import HEADER, fit

SLOTS = 128
ROOM = 6144
HISTORY = 256
HEAD = struct.Struct("<Q")
EVENT = struct.Struct("<QI4B960s")
START = HEAD.size + SLOTS * ROOM
SIZE = START + HISTORY * EVENT.size
assert SIZE <= 2**20


def views(rgb):
    if rgb.shape != (196, 336, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB")
    return [rgb] + [rgb[y : y + 98, x : x + 168] for y in (0, 98) for x in (0, 168)]


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("empty embedding")
    return x / norm


def pack(x):
    if x.shape != (5, 768):
        raise ValueError("expected five vectors")
    z = unit(x.astype(np.float32)) * np.sqrt(768)
    # Signed scalar quantizer with levels -1.5, -0.5, 0.5, 1.5.
    q = np.digitize(z, [-1.0, 0.0, 1.0]).astype(np.uint8).reshape(-1, 4)
    return (q[:, 0] | q[:, 1] << 2 | q[:, 2] << 4 | q[:, 3] << 6).tobytes()


def unpack(raw):
    if len(raw) != 960:
        raise ValueError("code length")
    q = np.frombuffer(raw, np.uint8)[:, None]
    x = ((q >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(5, 768).astype(
        np.float32
    ) - 1.5
    return unit(x)


def links(prev, now):
    sim = now[1:] @ prev[1:].T
    best = sim.argmax(axis=1)
    back = sim.argmax(axis=0)
    return tuple(
        int(j) if back[j] == i and sim[i, j] >= 0.8 else 255 for i, j in enumerate(best)
    )


class InstanceBank:
    __slots__ = ("data",)

    def __init__(self, buf=None):
        if buf is not None and len(buf) != SIZE:
            raise ValueError("wrong size")
        self.data = bytearray(SIZE if buf is None else buf)

    @property
    def n(self):
        return HEAD.unpack_from(self.data)[0]

    def at(self, i):
        if not max(0, self.n - HISTORY) <= i < self.n:
            raise IndexError(i)
        j, time, *rest = EVENT.unpack_from(
            self.data, START + (i % HISTORY) * EVENT.size
        )
        if j != i:
            raise ValueError("stale index")
        return time, tuple(rest[:4]), unpack(rest[4])

    def evidence(self, i):
        sites = spread(self.n, SLOTS)
        if i not in sites:
            return None
        pos = HEAD.size + sites.index(i) * ROOM
        stamp, n = HEADER.unpack_from(self.data, pos)
        if not 0 < n <= ROOM - 8 or (i >= self.n - HISTORY and self.at(i)[0] != stamp):
            raise ValueError("wrong evidence")
        return stamp, bytes(self.data[pos + 8 : pos + 8 + n])

    def chain(self, i, j):
        if not 0 <= j < 4:
            raise IndexError(j)
        out = []
        while True:
            stamp, prev, _ = self.at(i)
            out.append((i, stamp, j))
            if prev[j] == 255:
                return out, False
            if i == max(0, self.n - HISTORY):
                return out, True
            i, j = i - 1, prev[j]

    def push(self, stamp, rgb, features):
        i = self.n
        if not 0 <= stamp < 2**32 or (i and stamp <= self.at(i - 1)[0]):
            raise ValueError("timestamp")
        code = pack(features)
        prev = links(self.at(i - 1)[2], unpack(code)) if i else (255,) * 4
        sites = spread(i + 1, SLOTS)
        if sites[-1] == i:
            p = encode(Image.fromarray(rgb), stamp)
            fitted = fit(p[: 8 + HEADER.unpack_from(p)[1]], ROOM)
            if i >= SLOTS:
                old = spread(i, SLOTS)
                removed = next(j for j, t in enumerate(old) if t not in sites)
                pos = HEAD.size + removed * ROOM
                memoryview(self.data)[pos : START - ROOM] = memoryview(self.data)[
                    pos + ROOM : START
                ]
            pos = HEAD.size + min(i, SLOTS - 1) * ROOM
            self.data[pos : pos + ROOM] = fitted.ljust(ROOM, b"\0")
        EVENT.pack_into(
            self.data, START + (i % HISTORY) * EVENT.size, i, stamp, *prev, code
        )
        HEAD.pack_into(self.data, 0, i + 1)
