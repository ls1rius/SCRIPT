"""WebP payloads in the same 384-slot buffer, keeping the original image keys."""

import io

from PIL import Image

from script_core.double_grid import HEADER, ROOM, SIZE, DoubleGrid
from script_core.live_index import valid_packet
from script_core.packet_key8 import decode, quantize

SHAPES = ((336, 196), (252, 147), (168, 98), (84, 49), (1, 1))


def payload(image):
    if image.size != SHAPES[0] or image.mode != "RGB":
        raise ValueError("bad input")
    for shape in SHAPES:
        view = (
            image
            if shape == image.size
            else image.resize(shape, Image.Resampling.LANCZOS)
        )
        for q in (75, 50, 35, 23, 14, 8, 4, 1):
            buf = io.BytesIO()
            view.save(buf, "WEBP", quality=q, method=3)
            if buf.tell() + 8 <= ROOM:
                return buf.getvalue()
    raise ValueError("failed to encode")


def make(data, key, stamp):
    if len(data) + 8 > ROOM or len(key) != SIZE - ROOM:
        raise ValueError("invalid webp record")
    return (HEADER.pack(stamp, len(data)) + data).ljust(ROOM, b"\0") + key


class WebGrid(DoubleGrid):
    __slots__ = ()

    @staticmethod
    def make_slot(packet, size, encode):
        if size != SIZE:
            raise ValueError("invalid slot")
        valid_packet(packet)
        img = decode(packet[8:])
        return make(
            payload(img), quantize(encode(img)).tobytes(), HEADER.unpack_from(packet)[0]
        )

    @staticmethod
    def verify_record(data, start, size, n):
        DoubleGrid.verify_record(data, start, size, n)
        if (
            data[start + 8 : start + 12] != b"RIFF"
            or data[start + 16 : start + 20] != b"WEBP"
        ):
            raise ValueError("bad WebP header")

    def image(self, i):
        if not 0 <= i < min(384, self.n):
            raise IndexError(i)
        start = 4 + i * SIZE
        length = HEADER.unpack_from(self.storage, start)[1]
        with Image.open(
            io.BytesIO(self.storage[start + 8 : start + 8 + length]), formats=["WEBP"]
        ) as img:
            if img.size not in SHAPES:
                raise ValueError("bad dimensions")
            rgb = img.convert("RGB")
            return (
                rgb
                if rgb.size == SHAPES[0]
                else rgb.resize(SHAPES[0], Image.Resampling.BICUBIC)
            )
