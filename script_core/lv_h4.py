"""Online thumbnails with transformed four-bit keys, two fixed slot sizes."""

import io, struct
from PIL import Image
import numpy as np
from script_core.lv_mini import (
    Mini,
    LOG,
    BASE,
    COUNT,
    META,
    ROOM,
    BOOK,
    HEAD,
    HEADER,
    PACKED,
    admit,
    SHAPE,
    spread,
    pos,
    classify,
    update,
    thumbnail,
)
from script_core.lv_keybits import encode as compress


def enhanced(packet):
    ms, n = HEADER.unpack_from(packet)
    if n + 8 != len(packet):
        raise ValueError("length")
    with Image.open(io.BytesIO(packet[8:])) as im:
        image = im.convert("RGB").resize(SHAPE, Image.Resampling.LANCZOS)
    for q in (85, 75, 65, 55, 45, 35, 25, 15, 8, 1, 0):
        if not q:
            image = image.resize((1, 1)).resize(SHAPE)
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=q or 1, subsampling=2, optimize=True)
        data = buf.getvalue()
        if len(data) + 8 <= (ROOM + 384):
            return (HEADER.pack(ms, len(data)) + data).ljust((ROOM + 384), b"\0"), q
    raise ValueError("cannot fit")


class H4(Mini):
    __slots__ = ()
    magic = b"KB1H"
    room = ROOM
    stride = 4 + room + 384
    size = LOG + META.size + COUNT * stride

    def __init__(self, source, book):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32:
            raise ValueError("header")
        self.log = bytearray(LOG)
        self.images = bytearray(self.size - LOG)
        HEAD.pack_into(self.log, 0, self.magic, source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    def slot(self, j):
        start = META.size + self.stride * j
        return memoryview(self.images)[start : start + self.stride]

    def push(self, packet, key, matrix):
        closed, w = self.info
        magic, src, n, prior = self.header
        if closed or n >= 2**32 or key.shape != (768,) or key.dtype != np.int8:
            raise ValueError("input")
        previous = self.at(n - 1) if n else None
        ms = HEADER.unpack_from(packet)[0]
        if n and previous[0] >= ms:
            raise ValueError("time")
        bits = np.packbits(key >= 0).tobytes()
        jump = (
            (int.from_bytes(bits, "big") ^ int.from_bytes(prior, "big")).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(previous, raw, jump)
        victim = admit(n)
        quality = None
        if victim is not None:
            dest = n if n < COUNT else self.locate(victim)
            image, quality = (thumbnail if self.room == ROOM else enhanced)(packet)
            self.slot(dest)[:] = struct.pack("<I", n) + image + compress(key, "H")
            META.pack_into(self.images, 0, False, w + 1)
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(r << 4) | s for r, s in zip(raw, state)],
            jump,
            reset
        )
        HEAD.pack_into(self.log, 0, magic, src, n + 1, bits)
        return quality

    def encode(self):
        assert len(self.images) + len(self.log) == self.size
        return bytes(self.log) + bytes(self.images)

    @classmethod
    def restore(cls, b):
        if len(b) != cls.size:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, _ = obj.header
        if (
            magic != cls.magic
            or not min(n, COUNT) <= obj.info[1] <= n
            or sorted(obj.ordinal(i) for i in range(min(n, COUNT))) != spread(n, COUNT)
        ):
            raise ValueError("header or slots")
        return obj


class H4Large(H4):
    __slots__ = ()
    magic = b"KH4L"
    room = ROOM + 384
    stride = 4 + room + 384
    size = LOG + META.size + COUNT * stride
