"""Quality alternatives are independent transforms of one arriving JPEG."""

import io
import struct

from PIL import Image

from script_core.live_index import valid_packet
from script_core.packet_key8 import HEADER, ROOM, decode
from script_core.webp_grid import ROOM as LOW
from script_core.webp_grid import SHAPES, payload

EXTRA = 8192
LENGTH = struct.Struct("<I")
STRIDE = LOW + ROOM + EXTRA


def larger(image, jpeg):
    """Find the first fit at each budget. Only the current frame is needed."""
    limits = [EXTRA - 4, ROOM - 8]
    if len(jpeg) <= limits[1]:
        return jpeg, jpeg
    high = jpeg if len(jpeg) <= limits[0] else None
    for shape in SHAPES:
        view = (
            image
            if shape == image.size
            else image.resize(shape, Image.Resampling.LANCZOS)
        )
        for q in (90, 75, 50, 35, 23, 14, 8, 4, 1):
            buf = io.BytesIO()
            view.save(buf, "WEBP", quality=q, method=3)
            if high is None and buf.tell() <= limits[0]:
                high = buf.getvalue()
            if buf.tell() <= limits[1]:
                return high, buf.getvalue()
    raise ValueError("codec failure")


def options(packet):
    valid_packet(packet)
    stamp, _ = HEADER.unpack_from(packet)
    image = decode(packet[8:])
    lo = payload(image)
    high, mid = larger(image, packet[8:])
    assert len(lo) + 8 <= LOW and len(mid) + 8 <= ROOM and len(high) + 4 <= EXTRA
    return (
        (HEADER.pack(stamp, len(lo)) + lo).ljust(LOW, b"\0")
        + (HEADER.pack(stamp, len(mid)) + mid).ljust(ROOM, b"\0")
        + (LENGTH.pack(len(high)) + high).ljust(EXTRA, b"\0")
    )


def rgb(record, *, extra=False):
    if extra:
        off, n = 4, LENGTH.unpack_from(record)[0]
    else:
        off, n = 8, HEADER.unpack_from(record)[1]
    if not 0 < n <= len(record) - off:
        raise ValueError("bad payload")
    with Image.open(io.BytesIO(record[off : off + n]), formats=["JPEG", "WEBP"]) as img:
        if img.size not in SHAPES:
            raise ValueError("bad dimensions")
        image = img.convert("RGB")
        return (
            image
            if image.size == SHAPES[0]
            else image.resize(SHAPES[0], Image.Resampling.BICUBIC)
        )
