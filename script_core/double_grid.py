"""384-slot, fixed-size online packet store. Only the decoded image for reading is coarsened."""

import io

import numpy as np
from PIL import Image

from script_core.live_index import valid_packet
from script_core.packet_key8 import DIM, HEADER, PacketStream, decode, quantize
from script_core.packet_stream import COUNTER

COUNT = 384
SIZE = (2**20 - 4) // COUNT
ROOM = SIZE - DIM
assert SIZE == 2730 and ROOM == 1962


def compact(packet, image):
    if len(packet) <= ROOM:
        return packet
    t, _ = HEADER.unpack_from(packet)
    for divisor in (1, 2, 4, 8, 16, 32, 64, 512):
        view = image
        if divisor > 1:
            view = image.resize(
                tuple(max(1, n // divisor) for n in image.size), Image.Resampling.BOX
            ).resize(image.size, Image.Resampling.BILINEAR)
        for quality in (50, 40, 30, 20, 10, 5, 1):
            buf = io.BytesIO()
            view.save(buf, "JPEG", quality=quality, subsampling=2, optimize=True)
            if 8 + buf.tell() <= ROOM:
                return HEADER.pack(t, buf.tell()) + buf.getvalue()
    raise ValueError("cannot fit constant image")


class DoubleGrid(PacketStream):
    __slots__ = ()

    def __init__(self, capacity=COUNT):
        if capacity != COUNT:
            raise ValueError("requires 384 slots")
        self.capacity = capacity
        self.storage = bytearray(4 + capacity * SIZE)

    @staticmethod
    def make_slot(packet, size, encode):
        if size != SIZE:
            raise ValueError("bad slot width")
        valid_packet(packet)
        image = decode(packet[8:])
        code = quantize(encode(image))
        return compact(packet, image).ljust(ROOM, b"\0") + code.tobytes()

    @staticmethod
    def verify_record(data, start, size, n):
        PacketStream.verify_record(data, start, ROOM, n)
        code = np.frombuffer(data, offset=start + ROOM, dtype=np.int8, count=DIM)
        if size != SIZE or code.min() < -127 or np.abs(code).max() != 127:
            raise ValueError("bad key")

    @classmethod
    def restore(cls, data, capacity=COUNT):
        return super().restore(data, capacity)

    def matrix(self):
        if self.n < COUNT:
            raise ValueError("incomplete cache")
        return np.ndarray(
            (COUNT, DIM),
            dtype=np.int8,
            buffer=self.storage,
            offset=4 + ROOM,
            strides=(SIZE, 1),
        ).copy()

    def times(self):
        return [
            HEADER.unpack_from(self.storage, 4 + i * SIZE)[0] / 1000
            for i in range(min(self.n, COUNT))
        ]

    def image(self, i):
        if not 0 <= i < min(self.n, COUNT):
            raise IndexError(i)
        start = 4 + i * SIZE
        n = HEADER.unpack_from(self.storage, start)[1]
        return decode(self.storage[start + 8 : start + 8 + n])

    @classmethod
    def endpoint(cls, n, packets, encode):
        obj = cls()
        if n < COUNT:
            raise ValueError("too short")
        COUNTER.pack_into(obj.storage, 0, n)
        j = 0
        for j, p in enumerate(packets, 1):
            if j > COUNT:
                raise ValueError("too many records")
            obj.storage[4 + (j - 1) * SIZE : 4 + j * SIZE] = cls.make_slot(
                p, SIZE, encode
            )
        if j != COUNT:
            raise ValueError("too few records")
        return cls.restore(obj.storage)
