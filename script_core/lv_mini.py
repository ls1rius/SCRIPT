"""One bounded stream, packed event log and a denser thumbnail grid."""

import io, struct
from PIL import Image
import numpy as np
from script_core.lv_local import (
    Local,
    HEAD,
    BASE,
    BOOK,
    LOG,
    PACKED,
    pos,
    update,
    classify,
    HEADER,
    spread,
)

COUNT = 384
META = struct.Struct("<?Q")
STRIDE = (2**20 - LOG - META.size) // COUNT
ROOM = STRIDE - 4 - 768
SIZE = LOG + META.size + COUNT * STRIDE
SHAPE = (144, 84)


def thumbnail(packet):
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
        if len(data) + 8 <= ROOM:
            return (HEADER.pack(ms, len(data)) + data).ljust(ROOM, b"\0"), q
    raise ValueError("cannot fit")


def admit(n):
    if n < COUNT:
        return n
    half = 1 << ((n // COUNT).bit_length() - 1)
    if n % half:
        return None
    grid = spread(n + 1, COUNT)
    if grid[-1] != n:
        return None
    (drop,) = set(spread(n, COUNT)) - set(grid)
    return drop


class Mini(Local):
    __slots__ = ()

    def __init__(self, source, book):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32:
            raise ValueError("header")
        self.log = bytearray(LOG)
        self.images = bytearray(SIZE - LOG)
        HEAD.pack_into(self.log, 0, b"MIN1", source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    @property
    def info(self):
        return META.unpack_from(self.images)

    def slot(self, j):
        start = META.size + STRIDE * j
        return memoryview(self.images)[start : start + STRIDE]

    def ordinal(self, j):
        return struct.unpack_from("<I", self.slot(j))[0]

    def locate(self, i):
        return next(
            (j for j in range(min(COUNT, self.header[2])) if self.ordinal(j) == i), None
        )

    def evidence(self, i):
        if not 0 <= i < self.header[2]:
            raise LookupError(i)
        j = self.locate(i)
        return None if j is None else bytes(self.slot(j)[4:])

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
            image, quality = thumbnail(packet)
            self.slot(dest)[:] = struct.pack("<I", n) + image + key.tobytes()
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

    def close(self):
        closed, w = self.info
        if closed:
            raise ValueError("sealed")
        META.pack_into(self.images, 0, True, w)
        self.log[HEAD.size - 96 : HEAD.size] = bytes(96)

    def encode(self):
        assert len(self.images) + len(self.log) == SIZE
        return bytes(self.log) + bytes(self.images)

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, _ = obj.header
        if (
            magic != b"MIN1"
            or not min(n, COUNT) <= obj.info[1] <= n
            or sorted(obj.ordinal(i) for i in range(min(n, COUNT))) != spread(n, COUNT)
        ):
            raise ValueError("header or slots")
        return obj
