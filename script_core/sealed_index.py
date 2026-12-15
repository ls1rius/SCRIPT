"""Compact a completed 192-packet stream, append exact CPU-storable retrieval keys."""

import io
import struct

import numpy as np
from PIL import Image

from script_core.long_memory import CAPACITY, COUNT, HEIGHT, SLOT, WIDTH

DIM = 768
BATCH = 16
DTYPE = np.dtype("<f2")
BLOCK = DIM * DTYPE.itemsize
MAGIC = b"LVKEY001"
FOOT = struct.Struct("<8sII")
DIRECTORY = struct.Struct("<" + "I" * COUNT)
HEADER = struct.Struct("<II")
FIXED = 4 + COUNT * SLOT


def exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise ValueError("short record")
    return data


def decode(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.size != (WIDTH, HEIGHT):
            raise ValueError("image shape")
        return image.convert("RGB")


def layout(f):
    if f.seek(0, 2) != FIXED:
        raise ValueError("fixed source length")
    f.seek(0)
    if int.from_bytes(exact(f, 4), "little") < COUNT:
        raise ValueError("too few arrivals")
    offsets = []
    end = 4
    previous = -1
    for i in range(COUNT):
        f.seek(4 + i * SLOT)
        t, length = HEADER.unpack(exact(f, 8))
        if not 0 < length <= SLOT - 8 or t <= previous:
            raise ValueError("corrupt stream")
        offsets.append(end)
        end += 8 + length
        previous = t
    padded = end + end % 2
    size = padded + DIRECTORY.size + COUNT * BLOCK + FOOT.size
    return offsets, end, size


def seal(f, encode):
    """Use a private writable copy. False leaves the original scan format intact."""
    offsets, end, size = layout(f)
    if size > CAPACITY:
        return False
    for i, pos in enumerate(offsets):
        stop = offsets[i + 1] if i + 1 < COUNT else end
        f.seek(4 + i * SLOT)
        payload = exact(f, stop - pos)
        f.seek(pos)
        f.write(payload)
    f.seek(end)
    f.truncate()
    f.write(bytes(end % 2))
    f.write(DIRECTORY.pack(*offsets))
    start_keys = f.tell()
    for i in range(0, COUNT, BATCH):
        images = []
        for j in range(i, i + BATCH):
            f.seek(offsets[j])
            _, length = HEADER.unpack(exact(f, 8))
            images.append(decode(exact(f, length)))
        keys = encode(images)
        if (
            keys.dtype != DTYPE
            or keys.shape != (BATCH, DIM)
            or not np.isfinite(keys).all()
        ):
            raise ValueError("image features must be finite FP16")
        f.seek(start_keys + i * BLOCK)
        f.write(keys.tobytes(order="C"))
    f.write(FOOT.pack(MAGIC, end, start_keys))
    f.flush()
    assert f.seek(0, 2) == size
    return True


class Index:
    def __init__(self, f):
        self.file = f
        self.size = f.seek(0, 2)
        if not FOOT.size + COUNT * BLOCK + DIRECTORY.size + 4 < self.size <= CAPACITY:
            raise ValueError("index size")
        f.seek(0)
        self.arrivals = int.from_bytes(exact(f, 4), "little")
        f.seek(-FOOT.size, 2)
        magic, end, start = FOOT.unpack(exact(f, FOOT.size))
        if (
            magic != MAGIC
            or start != end + end % 2 + DIRECTORY.size
            or start + COUNT * BLOCK + FOOT.size != self.size
            or self.arrivals < COUNT
        ):
            raise ValueError("bad index")
        f.seek(start - DIRECTORY.size)
        self.pos = [*DIRECTORY.unpack(exact(f, DIRECTORY.size)), end]
        if self.pos[0] != 4 or any(
            not 8 < b - a <= SLOT for a, b in zip(self.pos, self.pos[1:])
        ):
            raise ValueError("bad directory")
        self.start = start
        self.decodes = 0

    def keys(self):
        self.file.seek(self.start)
        matrix = np.frombuffer(exact(self.file, COUNT * BLOCK), dtype=DTYPE).reshape(
            COUNT, DIM
        )
        if not np.isfinite(matrix).all():
            raise ValueError("corrupt keys")
        return matrix

    def record(self, i):
        if not 0 <= i < COUNT:
            raise IndexError(i)
        f = self.file
        f.seek(self.pos[i])
        t, length = HEADER.unpack(exact(f, 8))
        if self.pos[i + 1] - self.pos[i] != 8 + length:
            raise ValueError("record length mismatch")
        return t, exact(f, length)

    def get(self, scores):
        if np.shape(scores) != (COUNT,) or not np.isfinite(scores).all():
            raise ValueError("bad scores")
        idx = sorted(np.argsort(-np.asarray(scores), kind="stable")[:16].tolist())
        selected = []
        for i in idx:
            t, payload = self.record(i)
            selected.append((t / 1000, decode(payload)))
            self.decodes += 1
        return selected
