"""Byte-capped JPEG retention with a causal local eviction score.

Each packet contains a uint32 timestamp, uint32 JPEG length, JPEG bytes and
a 12x7 luma thumbnail. Both methods pay for the same descriptor. Working
arrays during eviction are derived only from currently live packets.
"""

import io
import struct

import numpy as np
from PIL import Image

from script_core.long_memory import CAPACITY, HEIGHT, WIDTH, encode

THUMB = 84


def packet(image, millis):
    buf = encode(image, millis)
    size = 8 + struct.unpack_from("<I", buf, 4)[0]
    thumb = image.convert("L").resize((12, 7), Image.Resampling.BOX)
    return buf[:size] + thumb.tobytes()


class ByteMemory:
    def __init__(self, content, capacity=CAPACITY):
        self.content = content
        self.capacity = capacity
        self.size = 4
        self.packets = []
        self.n = 0

    def victim(self, incoming):
        views = self.packets + [incoming]
        times = np.fromiter(
            (struct.unpack_from("<I", p)[0] for p in views), dtype=np.float64
        )
        gaps = np.diff(times)
        assert gaps.min() > 0
        # The increment of summed squared inter-frame gaps after removing i is 2*left*right.
        cost = gaps[:-1] * gaps[1:]
        if self.content:
            features = (
                np.frombuffer(b"".join(p[-THUMB:] for p in views), dtype=np.uint8)
                .reshape(-1, THUMB)
                .astype(np.int16)
            )
            change = np.abs(np.diff(features, axis=0)).mean(axis=1)
            novelty = np.minimum(change[:-1], change[1:])
            # A transient appearance differs from both neighbours.
            cost *= 1 + 4 * np.minimum(1, novelty / 48)
        return int(cost.argmin()) + 1

    def push(self, buf):
        if len(buf) + 4 > self.capacity:
            raise ValueError("frame exceeds capacity")
        while self.size + len(buf) > self.capacity:
            if len(self.packets) < 2:
                raise ValueError("capacity must fit both endpoints")
            self.size -= len(self.packets.pop(self.victim(buf)))
        self.packets.append(buf)
        self.size += len(buf)
        self.n += 1
        assert self.size <= self.capacity

    def save(self, path):
        with path.open("xb") as f:
            f.write(struct.pack("<I", self.n))
            for p in self.packets:
                f.write(p)
        assert path.stat().st_size == self.size <= self.capacity


def unpack(path):
    assert 4 < path.stat().st_size <= CAPACITY
    times = []
    images = []
    with path.open("rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        while hdr := f.read(8):
            millis, length = struct.unpack("<II", hdr)
            times.append(millis / 1000)
            images.append(Image.open(io.BytesIO(f.read(length))).convert("RGB"))
            assert len(f.read(THUMB)) == THUMB
    assert (
        times == sorted(set(times))
        and len(times) <= n
        and all(im.size == (WIDTH, HEIGHT) for im in images)
    )
    return n, times, images
