"""Bounded image packet store with optional sharing across 14 exact live slots."""

import struct

import cv2
import numpy as np

from script_core.early_memory import demand, spread

SHAPE = (196, 336, 3)
YUV = 196 * 336 * 3 // 2
COUNT = struct.Struct("<Q")
HEADER = struct.Struct("<Qdi")
BUDGET = 8 * (196 * 336 * 3 + 16) + COUNT.size
LIMIT = (BUDGET - COUNT.size) // 14 - HEADER.size


def encode(image):
    if image.shape != SHAPE or image.dtype != np.uint8:
        raise ValueError("expected RGB uint8")
    ok, payload = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("png")
    return payload.tobytes()


def decode(blob):
    a = np.frombuffer(blob, dtype=np.uint8)
    if len(blob) == YUV and not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("I420 requires an explicit format")
    x = cv2.imdecode(a, cv2.IMREAD_COLOR)
    if x is None or x.shape != SHAPE:
        raise ValueError("invalid PNG")
    return x


def rgb(code, blob):
    if len(blob) != abs(code) or code == 0:
        raise ValueError("invalid payload length")
    if code > 0:
        return decode(blob)
    if code != -YUV:
        raise ValueError("bad I420")
    return cv2.cvtColor(
        np.frombuffer(blob, np.uint8).reshape(294, 336), cv2.COLOR_YUV2RGB_I420
    )


def shrink(entry):
    i, t, code, packet = entry
    assert code > YUV
    payload = cv2.cvtColor(decode(packet), cv2.COLOR_RGB2YUV_I420).tobytes()
    assert len(payload) == YUV
    return i, t, -YUV, payload


def pack(records, pooled):
    if len(records) > 14:
        raise ValueError("too many images")
    entries = list(records)

    def size():
        return (
            COUNT.size + HEADER.size * len(entries) + sum(len(e[-1]) for e in entries)
        )

    changed = []
    while entries:
        i = max(range(len(entries)), key=lambda j: (entries[j][2], -entries[j][0]))
        fits = size() <= BUDGET if pooled else entries[i][2] <= LIMIT
        if fits:
            break
        changed.append(entries[i][0])
        entries[i] = shrink(entries[i])
    assert size() <= BUDGET
    return entries, size(), changed


class PacketBank:
    """Only the byte array persists between calls, plus the fixed configuration."""

    __slots__ = ("data", "pooled")
    packer = staticmethod(pack)
    decoder = staticmethod(rgb)

    def __init__(self, pooled):
        self.data = bytearray(BUDGET)
        self.pooled = pooled

    @property
    def n(self):
        return COUNT.unpack_from(self.data)[0]

    def entries(self):
        if not self.n:
            return []
        pos = COUNT.size
        entries = []
        for i in sorted(demand(self.n)):
            j, t, code = HEADER.unpack_from(self.data, pos)
            pos += HEADER.size
            end = pos + abs(code)
            if j != i or end > BUDGET or code <= 0 and code != -YUV:
                raise ValueError("invalid packet")
            entries.append((i, t, code, bytes(self.data[pos:end])))
            pos = end
        return entries

    def push(self, t, payload):
        n = self.n + 1
        target = set(demand(n))
        saved = [e for e in self.entries() if e[0] in target]
        if n - 1 in target:
            if not payload:
                raise ValueError("missing arrival")
            saved.append((n - 1, t, len(payload), payload))
        if {v[0] for v in saved} != target:
            raise ValueError("unavailable history")
        live, size, changed = self.packer(saved, self.pooled)
        COUNT.pack_into(self.data, 0, n)
        pos = COUNT.size
        for i, ts, code, packet in live:
            HEADER.pack_into(self.data, pos, i, ts, code)
            pos += HEADER.size
            self.data[pos : pos + len(packet)] = packet
            pos += len(packet)
        self.data[pos:] = bytes(BUDGET - pos)
        assert len(self.data) == BUDGET and pos == size
        return size, changed

    def readout(self):
        live = {i: (t, code, blob) for i, t, code, blob in self.entries()}
        return [
            (i, live[i][0], live[i][1], self.decoder(*live[i][1:]))
            for i in spread(self.n, 16)[:8]
        ]
