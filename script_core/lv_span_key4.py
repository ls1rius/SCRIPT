"""Fixed-size thumbnail slot with an int4 visual key."""

import struct
import cv2
import numpy as np
from script_core.lv_span import Span
from script_core.lv_dispute import TH, ordinal

KEY = 408
LIMIT = TH - 6 - KEY


def pack(key):
    if key.shape != (768,) or key.dtype != np.int8 or not key.any():
        raise ValueError("int8 key")
    blocks = key.astype(np.int16).reshape(24, 32)
    scale = np.abs(blocks).max(1)
    q = np.rint(7 * blocks / np.maximum(1, scale[:, None])).astype(np.int8).reshape(-1)
    u = (q + 7).astype(np.uint8)
    return scale.astype(np.uint8).tobytes() + (u[::2] | (u[1::2] << 4)).tobytes()


def unpack(key):
    if len(key) != KEY:
        raise ValueError("size")
    v = np.frombuffer(key, np.uint8)
    u = v[24:]
    q = np.stack((u & 15, u >> 4), axis=1).reshape(24, 32).astype(float)
    if np.any(q > 14) or not v[:24].any():
        raise ValueError("bad key")
    return ((q - 7) * v[:24, None] / 7).reshape(-1)


def encode(packet, i, key):
    image = cv2.imdecode(
        np.frombuffer(packet, np.uint8, offset=8), cv2.IMREAD_REDUCED_COLOR_4
    )
    small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
    for quality in (65, 40, 20, 10, 5, 1):
        ok, buf = cv2.imencode(
            ".jpg",
            small,
            [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1],
        )
        if ok and len(buf) <= LIMIT:
            h = struct.pack("<IH", i, len(buf))
            return (
                (h + buf.tobytes()).ljust(TH - KEY, b"\0") + pack(key),
                small,
                quality,
            )
    raise ValueError("JPEG overflow")


class Keyed(Span):
    __slots__ = ()

    def __init__(self, source, book, mode):
        super().__init__(source, book, mode)
        self.log[0] = ord("K")

    @classmethod
    def restore(cls, b):
        if b[:4] not in (b"KS1P", b"KW1P"):
            raise ValueError("keyed format")
        x = super().restore(b"D" + b[1:])
        x.log[0] = ord("K")
        for pair in x.pairs():
            for t in pair:
                if not 0 < struct.unpack_from("<H", t, 4)[0] <= LIMIT:
                    raise ValueError("JPEG length")
                unpack(t[-KEY:])
        return x

    def push(self, packet, key, matrix, *, tiny=None):
        if tiny is None:
            tiny = encode(packet, self.header[2], key)[0]
        return super().push(packet, key, matrix, tiny=tiny)

    def thumbnails(self):
        return {ordinal(t): unpack(t[-KEY:]) for pair in self.pairs() for t in pair}
