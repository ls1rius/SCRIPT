"""Use otherwise zero bytes after live JPEGs for an observation and its disputed prior."""

import struct
import cv2
import numpy as np
from script_core.lv_fasttrace import Trace
from script_core.lv_expand import (
    SIZE as BASE_SIZE,
    COUNT,
    STRIDE,
    META,
    LOG,
    ROOM,
    HEADER,
)
from script_core.lv_fastlookup import ORD
from script_core.lv_compact import CAP

AUX = struct.Struct("<II")
SIZE = BASE_SIZE + AUX.size
TH = 1024
LIMIT = 24
SCRATCH = 4 * TH
MAX = SCRATCH + 2 * TH * LIMIT
assert SIZE <= 2**20


def thumbnail(packet, i):
    image = cv2.imdecode(
        np.frombuffer(packet, np.uint8, offset=8), cv2.IMREAD_REDUCED_COLOR_4
    )
    if image is None:
        raise ValueError("invalid JPEG")
    small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
    for q in (65, 40, 20, 5, 1):
        ok, buf = cv2.imencode(
            ".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
        )
        if ok and len(buf) <= TH - 6:
            return (struct.pack("<IH", i, len(buf)) + buf.tobytes()).ljust(TH, b"\0")
    raise ValueError("thumbnail overflow")


def ordinal(t):
    return ORD.unpack_from(t)[0]


class Dispute(Trace):
    __slots__ = ("extra",)

    def __init__(self, source, book, mode):
        if mode not in ("P", "A"):
            raise ValueError("invalid mode")
        super().__init__(source, book)
        self.log[0:4] = b"DP1" + mode.encode()
        self.extra = bytearray(AUX.size)

    def regions(self):
        used = min(self.header[2], COUNT)
        for j in range(COUNT):
            p = META.size + j * STRIDE + 4
            end = p + ROOM
            if j < used:
                _, length = HEADER.unpack_from(self.images.data, p)
                p += length + 8
                if p > end:
                    raise ValueError("invalid JPEG")
            if p < end:
                yield p, end

    def unpack(self):
        length, commits = AUX.unpack(self.extra)
        if length > LIMIT or commits < length:
            raise ValueError("invalid queue")
        target = SCRATCH + length * 2 * TH
        buf = bytearray()
        for a, b in self.regions():
            buf.extend(self.images.data[a : min(b, a + target - len(buf))])
            if len(buf) == target:
                break
        if len(buf) < target:
            if length:
                raise ValueError("truncated queue")
            buf.extend(bytes(target - len(buf)))
        return buf, commits

    def repack(self, buf, commits, old_used):
        # The layout can move on a grid write. Clear the previous occupied prefix,
        # including any suffix abandoned after compaction.
        regions = list(self.regions())
        capacity = sum(b - a for a, b in regions)
        slots = min(LIMIT, max(0, (capacity - SCRATCH) // (2 * TH)))
        excess = max(0, len(buf) - SCRATCH - slots * 2 * TH)
        if excess:
            del buf[SCRATCH : SCRATCH + excess]
        if capacity < SCRATCH:
            buf[:] = bytes(SCRATCH)
        AUX.pack_into(self.extra, 0, (len(buf) - SCRATCH) // (2 * TH), commits)
        payload = buf.ljust(old_used, b"\0")
        offset = 0
        for a, b in regions:
            amount = min(b - a, len(payload) - offset)
            self.images.data[a : a + amount] = payload[offset : offset + amount]
            offset += amount
            if offset == len(payload):
                break
        return capacity, excess // (2 * TH)

    def push(self, packet, key, matrix, *, tiny=None):
        n = self.header[2]
        if tiny is None:
            tiny = thumbnail(packet, n)
        if len(tiny) != TH or ordinal(tiny) != n:
            raise ValueError("wrong thumbnail")
        buf, commits = self.unpack()
        old_used = len(buf)
        writes = self.images.header[-1]
        prev = self.at(n - 1) if n else None
        super().push(packet, key, matrix)
        if self.images.header[-1] != writes:
            old_used += ROOM
        r = self.at(n)
        bad = [j for j in range(2, 5) if r[j + 6] and r[j + 1] != r[j + 6]]
        committed = False
        if bad:
            j = bad[0] - 1
            support = buf[j * TH : (j + 1) * TH]
            if support[4:6] != b"\0\0" and buf[4:6] != b"\0\0":
                left = support if self.log[3] == ord("P") else buf[:TH]
                buf.extend(left)
                buf.extend(tiny)
                commits += 1
                committed = True
        buf[:TH] = tiny
        for j in range(2, 5):
            if not r[-1] and r[j + 1] and r[j + 1] == prev[j + 1]:
                buf[(j - 1) * TH : j * TH] = tiny
            elif r[-1] or not r[j + 6]:
                buf[(j - 1) * TH : j * TH] = bytes(TH)
        free, dropped = self.repack(buf, commits, old_used)
        return free, dropped, committed

    def close(self):
        buf, commits = self.unpack()
        buf[:SCRATCH] = bytes(SCRATCH)
        self.repack(buf, commits, len(buf))
        super().close()

    def pairs(self):
        buf, _ = self.unpack()
        return [
            (bytes(buf[t : t + TH]), bytes(buf[t + TH : t + 2 * TH]))
            for t in range(SCRATCH, len(buf), 2 * TH)
        ]

    def encode(self):
        return bytes(self.log) + bytes(self.images.data) + bytes(self.extra)

    def stripped(self):
        data = self.images.data.copy()
        for a, b in self.regions():
            data[a:b] = bytes(b - a)
        return b"EX16" + bytes(self.log[4:]) + bytes(data)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE or b[:4] not in (b"DP1A", b"DP1P"):
            raise ValueError("header")
        x = super().restore(b"EX16" + b[4:BASE_SIZE])
        x.log[:4] = b[:4]
        x.extra = bytearray(b[BASE_SIZE:])
        buf, _ = x.unpack()
        if x.images.header[1] and any(buf[:SCRATCH]):
            raise ValueError("scratch")
        return x

    def evidence(self, i):
        v = super().evidence(i)
        if v is not None:
            end = 8 + HEADER.unpack_from(v)[1]
            return v[:end].ljust(ROOM, b"\0") + v[ROOM:]

    def read_picture(self, i):
        self.at(i)
        v = self.evidence(i)
        if v is not None:
            return "grid", v[8 : 8 + HEADER.unpack_from(v)[1]]
        for pair in self.pairs():
            for t in pair:
                if ordinal(t) == i:
                    return "thumb", t[6 : 6 + struct.unpack_from("<H", t, 4)[0]]
        return None

    def query(self, i=None, *, retrospective=False):
        result = super().query(i, retrospective=retrospective)
        i = result["ordinal"]
        live = {ordinal(t) for pair in self.pairs() for t in pair}
        if i in live:
            result["observation_image"] = i
        first = max(0, self.header[2] - CAP)
        for j, f in enumerate(result["fields"].values()):
            b = f["belief_code"]
            if not b or f["belief_image"] or not live:
                continue
            t = i
            r = self.at(t)
            while t > first and not r[-1] and r[j + 6] == b:
                prev = self.at(t - 1)
                if r[j + 1] == prev[j + 1] == b and (t in live or t - 1 in live):
                    k = t if t in live else t - 1
                    f.update(
                        belief_image=dict(ordinal=k, ms=self.at(k)[0], pair=[t - 1, t]),
                        trace="available",
                    )
                    break
                r = prev
                t -= 1
        return result
