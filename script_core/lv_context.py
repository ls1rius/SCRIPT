"""Attach a sign sketch of the other block observations to each retained picture."""

import numpy as np
from script_core.lv_local import Local, Windows, COUNT, BLOCK, ROOM, SIZE

WIDTH = 96
TOTAL = SIZE + COUNT * WIDTH
assert TOTAL <= 2**20


class ContextWindows(Windows):
    __slots__ = ("tags",)

    def __init__(self):
        super().__init__("F")
        self.tags = bytearray(COUNT * WIDTH)

    def commit_window(self, owner, n, g, w):
        m = n - g * BLOCK
        # The block is still resident. Do not fetch evicted packets at query time.
        x = np.stack(
            [
                np.frombuffer(self.payload(COUNT + j), np.int8, offset=ROOM)
                for j in range(int(m > 1), m)
            ]
        )
        tag = np.packbits(x.sum(0, dtype=np.int16) >= 0).tobytes()
        groups, writes = super().commit_window(owner, n, g, w)
        if writes > w:
            j = next(j for j in range(min(groups, COUNT)) if self.info(j)[1] == g)
            self.tags[j * WIDTH : (j + 1) * WIDTH] = tag
        return groups, writes


class Context(Local):
    __slots__ = ()

    def __init__(self, source, book):
        super().__init__(source, book, "F")
        self.images = ContextWindows()

    def encode(self):
        return super().encode() + bytes(self.images.tags)

    @classmethod
    def restore(cls, buf):
        if len(buf) != TOTAL:
            raise ValueError("size")
        obj = super().restore(buf[:SIZE])
        if obj.images.header[0] != b"F":
            raise ValueError("arm")
        win = ContextWindows()
        win.data[:] = obj.images.data
        win.tags[:] = buf[SIZE:]
        obj.images = win
        return obj
