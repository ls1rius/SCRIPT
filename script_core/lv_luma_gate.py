"""Single-request luma abstention on a bounded chronological H4 store."""

import struct
import numpy as np
import cv2
from script_core.lv_h4 import H4, HEADER, COUNT, META
from script_core.lv_journal import CAP

Y = 336 * 196
JUMP = struct.Struct("<I")
OFFSET = 4 + CAP * JUMP.size
SIZE = H4.size + OFFSET + Y
MAGIC = b"LLG1"
assert SIZE <= 2**20


def luma(packet):
    _, n = HEADER.unpack_from(packet)
    if len(packet) != n + 8:
        raise ValueError("packet")
    rgb = cv2.imdecode(np.frombuffer(packet, np.uint8, offset=8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape != (196, 336, 3):
        raise ValueError("shape")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2YUV_I420)[:196].reshape(-1)


class Gate:
    __slots__ = ("core", "extra")

    def __init__(self, k, book):
        self.core = H4(k, book)
        self.extra = bytearray(OFFSET + Y)
        self.extra[:4] = MAGIC

    def encode(self):
        return self.core.encode() + bytes(self.extra)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE or b[H4.size : H4.size + 4] != MAGIC:
            raise ValueError("layout")
        s = cls.__new__(cls)
        s.core = H4.restore(b[: H4.size])
        s.extra = bytearray(b[H4.size :])
        if s.core.info[0] and any(s.extra[OFFSET:]):
            raise ValueError("scratch")
        if np.frombuffer(s.extra, "<u4", CAP, 4).max() > 255 * Y:
            raise ValueError("score")
        return s

    def delta(self, i):
        n = self.core.header[2]
        if not max(0, n - CAP) <= i < n:
            raise LookupError("outside journal")
        return JUMP.unpack_from(self.extra, 4 + 4 * (i % CAP))[0]

    def push(self, packet, key, matrix):
        y = luma(packet)
        n = self.core.header[2]
        prior = np.frombuffer(self.extra, np.uint8, Y, OFFSET)
        v = int(cv2.norm(prior, y, cv2.NORM_L1)) if n else 0
        q = self.core.push(packet, key, matrix)
        JUMP.pack_into(self.extra, 4 + 4 * (n % CAP), v)
        prior[:] = y
        return q

    def close(self):
        self.core.close()
        self.extra[OFFSET:] = bytes(Y)

    def lookup(self, i, policy):
        if policy not in ("G", "A", "J", "I", "U"):
            raise ValueError("policy")
        n = self.core.header[2]
        ms = self.core.at(i)[0]
        ids = np.ndarray(
            min(n, COUNT),
            "<u4",
            buffer=self.core.images,
            offset=META.size,
            strides=(self.core.stride,),
        )
        prior = np.where(ids <= i, ids.astype(np.int64), -1)
        j = int(prior.argmax())
        t = int(prior[j])
        if t < max(0, n - CAP):
            return None
        if (policy == "A" and ms - self.core.at(t)[0] > 1000) or (
            policy == "J" and i - t > 1
        ):
            return None
        if policy != "U":
            cumulative = 0
            for k in range(t + 1, i + 1):
                jump = self.delta(k)
                cumulative += jump
                if jump >= 24 * Y or policy == "I" and cumulative >= 24 * Y:
                    return None
        return t, j

    def query(self, i, policy):
        hit = self.lookup(i, policy)
        if hit is None:
            return None, None
        t, j = hit
        data = self.core.slot(j)[4:]
        ms, length = HEADER.unpack_from(data)
        if ms != self.core.at(t)[0] or not 0 < length <= self.core.room - 8:
            raise ValueError("stale slot")
        return t, bytes(data[8 : 8 + length])
