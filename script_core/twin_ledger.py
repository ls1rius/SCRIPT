"""Image slots and bounded, timestamped observations with a version chain."""

import struct
import cv2
import numpy as np
from script_core.online_retention import spread
from script_core.twin_pool import SHAPE, YUV

HEAD = struct.Struct("<Q")
LIVE = struct.Struct("<Qd")
OBS = struct.Struct("<QdQB96s")
CAP = 2048
EMPTY = 2**64 - 1
BASE = HEAD.size + 8 * (LIVE.size + YUV)
SIZE = BASE + CAP * OBS.size
assert SIZE <= 2**20


class Ledger:
    __slots__ = ("data",)

    def __init__(self, buf=None):
        if buf is not None and len(buf) != SIZE:
            raise ValueError("bad size")
        self.data = bytearray(SIZE if buf is None else buf)

    @property
    def n(self):
        return HEAD.unpack_from(self.data)[0]

    def at(self, i):
        if not max(0, self.n - CAP) <= i < self.n:
            raise IndexError(i)
        obs = OBS.unpack_from(self.data, BASE + (i % CAP) * OBS.size)
        if obs[0] != i:
            raise ValueError("history corruption")
        return obs

    def slots(self):
        return [
            LIVE.unpack_from(self.data, HEAD.size + j * (LIVE.size + YUV))
            for j in range(min(self.n, 8))
        ]

    def version(self, i):
        k, t, prev, label, code = self.at(i)
        return dict(
            ordinal=k,
            time=t,
            previous_change=None if prev == EMPTY else prev,
            stale_link=prev != EMPTY and prev < self.n - CAP,
            action_proxy=label,
            live=k in dict(self.slots()),
            code=code,
        )

    def push(self, t, image, key, actions):
        n = self.n
        if (
            not np.isfinite(t)
            or t < 0
            or image.shape != SHAPE
            or image.dtype != np.uint8
        ):
            raise ValueError("frame")
        if key.shape != (768,) or key.dtype != np.int8 or actions.shape != (33, 768):
            raise ValueError("encoder")
        label = int(np.argmax(actions @ key.astype(np.float32)))
        prev = EMPTY
        if n:
            _, last, before, a, _ = self.at(n - 1)
            if not last < t:
                raise ValueError("time")
            prev = before if a == label else n - 1
        sites = spread(n + 1, 8)
        if sites[-1] == n:
            width = LIVE.size + YUV
            if n >= 8:
                old = [k for k, _ in self.slots()]
                drop = next(j for j, k in enumerate(old) if k not in sites)
                start = HEAD.size + drop * width
                memoryview(self.data)[start : BASE - width] = memoryview(self.data)[
                    start + width : BASE
                ]
            p = HEAD.size + min(n, 7) * width
            enc = cv2.cvtColor(image, cv2.COLOR_RGB2YUV_I420)
            LIVE.pack_into(self.data, p, n, t)
            self.data[p + LIVE.size : p + width] = enc.tobytes()
        OBS.pack_into(
            self.data,
            BASE + (n % CAP) * OBS.size,
            n,
            t,
            prev,
            label,
            np.packbits(key >= 0).tobytes(),
        )
        HEAD.pack_into(self.data, 0, n + 1)
