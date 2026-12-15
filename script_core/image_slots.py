"""Fixed bytearray of RGB frames and (observation index, timestamp) headers."""

import struct

HEADER = struct.Struct("<Qd")


class Slots:
    def __init__(self, capacity, pixels):
        if min(capacity, pixels) < 1:
            raise ValueError("size")
        self.capacity = capacity
        self.width = HEADER.size + pixels
        self.data = bytearray(capacity * self.width)
        self.count = 0
        self.used = 0

    def entries(self):
        for pos in range(0, self.used * self.width, self.width):
            i, t = HEADER.unpack_from(self.data, pos)
            yield i, t, memoryview(self.data)[pos + HEADER.size : pos + self.width]

    def push(self, t, rgb, keep):
        idx = self.count
        keep = set(keep)
        if len(rgb) != self.width - HEADER.size or len(keep) > self.capacity:
            raise ValueError("payload size or capacity")
        if not keep <= {i for i, _, _ in self.entries()} | {idx}:
            raise ValueError("not available on this arrival")
        dest = 0
        for src in range(0, self.used * self.width, self.width):
            if HEADER.unpack_from(self.data, src)[0] in keep:
                if dest != src:
                    memoryview(self.data)[dest : dest + self.width] = memoryview(
                        self.data
                    )[src : src + self.width]
                dest += self.width
        if idx in keep:
            HEADER.pack_into(self.data, dest, idx, t)
            memoryview(self.data)[dest + HEADER.size : dest + self.width] = rgb
        self.used = len(keep)
        self.count += 1
