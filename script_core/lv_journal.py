"""Finite LVBench state log. Observation IDs are never reused within a stream."""

import struct, json
import numpy as np
from script_core.lv_edge import Store, SIZE as IMAGES, COUNT, HEAD as IMAGE_HEAD, STRIDE
from script_core.packet_key8 import HEADER, ROOM, SMALL

BOOK = 53248
CAP = 8704
HEAD = struct.Struct("<4s32sQ96s")
EVENT = struct.Struct("<I5B5BHB")
DTYPE = np.dtype(
    [
        ("ms", "<u4"),
        ("raw", "u1", 5),
        ("state", "u1", 5),
        ("delta", "<u2"),
        ("reset", "u1"),
    ]
)
BASE = HEAD.size + BOOK
SIZE = BASE + CAP * EVENT.size + IMAGES
CUTS = (0, 11, 25, 39, 53, 64)
assert SIZE <= 2**20 and DTYPE.itemsize == EVENT.size


def unit(x):
    f = x.astype(np.float32)
    return f / np.linalg.norm(f, axis=-1, keepdims=True)


def prototypes(book):
    return unit(
        np.frombuffer(book, np.int8, count=64 * 768, offset=4096).reshape(64, 768)
    )


def classify(x, matrix):
    logits = matrix @ x.astype(np.float32)
    return tuple(int(np.argmax(logits[a:b])) for a, b in zip(CUTS, CUTS[1:]))


def update(previous, raw, jump):
    reset = previous is None or jump > 192 or tuple(previous[1:3]) != raw[:2]
    if reset:
        return (0,) * 5, True
    return (
        tuple(
            x if x == y else old
            for x, y, old in zip(raw, previous[1:6], previous[6:11])
        ),
        False,
    )


def offset(i):
    return BASE + (i % CAP) * EVENT.size


class Journal:
    __slots__ = ("log", "images")

    def __init__(self, source, book):
        src = source.encode()
        if len(book) != BOOK or not 0 < len(src) <= 32 or b"\0" in src:
            raise ValueError("header")
        self.log = bytearray(SIZE - IMAGES)
        self.images = Store("U")
        HEAD.pack_into(self.log, 0, b"LVJ1", src, 0, b"")
        self.log[HEAD.size : BASE] = book

    @property
    def header(self):
        return HEAD.unpack_from(self.log)

    def words(self):
        return json.loads(bytes(self.log[HEAD.size : HEAD.size + 4096]).rstrip(b"\0"))[
            "fields"
        ]

    def matrix(self):
        return prototypes(memoryview(self.log)[HEAD.size : BASE])

    def at(self, i):
        n = self.header[2]
        if not max(0, n - CAP) <= i < n:
            raise LookupError("observation expired or not yet received")
        return EVENT.unpack_from(self.log, offset(i))

    def push(self, packet, matrix):
        if len(packet) != SMALL or self.images.header[1]:
            raise ValueError("invalid packet or sealed")
        magic, src, n, prior = self.header
        ms = HEADER.unpack_from(packet)[0]
        previous = self.at(n - 1) if n else None
        if n and previous[0] >= ms:
            raise ValueError("non-monotone")
        key = np.frombuffer(packet, np.int8, offset=ROOM)
        if not np.any(key):
            raise ValueError("zero key")
        code = np.packbits(key >= 0).tobytes()
        jump = (
            (
                int.from_bytes(code, "little") ^ int.from_bytes(prior, "little")
            ).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(previous, raw, jump)
        self.images.push(packet)
        EVENT.pack_into(self.log, offset(n), ms, *raw, *state, jump, reset)
        HEAD.pack_into(self.log, 0, magic, src, n + 1, code)

    def close(self):
        self.images.close()
        self.log[HEAD.size - 96 : HEAD.size] = bytes(96)

    def encode(self):
        if len(self.log) + len(self.images.data) != SIZE:
            raise ValueError("size")
        return bytes(self.log) + bytes(self.images.data)

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(buf[:-IMAGES])
        obj.images = Store("U")
        obj.images.data[:] = buf[-IMAGES:]
        if (
            obj.header[0] != b"LVJ1"
            or obj.images.header[0] != b"U"
            or obj.images.header[2] != obj.header[2]
        ):
            raise ValueError("header mismatch")
        return obj

    def records(self):
        n = self.header[2]
        data = np.frombuffer(self.log, DTYPE, count=CAP, offset=BASE)
        return data[np.arange(max(0, n - CAP), n) % CAP]

    def evidence(self, i):
        n = self.header[2]
        if not 0 <= i < n:
            raise LookupError(i)
        for j in range(min(n, COUNT)):
            if self.images.info(j)[0] == i:
                p = bytes(self.images.payload(j))
                if i >= n - CAP and HEADER.unpack_from(p)[0] != self.at(i)[0]:
                    raise ValueError("bad link")
                return p
        return None

    def snapshot(self, i=None):
        _, src, n, _ = self.header
        if i is None:
            i = n - 1
        row = self.at(i)
        first = max(n - CAP, 0)
        episode = i
        while episode > first and not self.at(episode)[-1]:
            episode -= 1
        origin = episode if self.at(episode)[-1] else None
        out = {}
        for j, (field, labels) in enumerate(self.words().items()):
            value = row[6 + j]
            start = i
            while start > episode and self.at(start - 1)[6 + j] == value:
                start -= 1
            end = i + 1
            while end < n:
                following = self.at(end)
                if following[-1] or following[6 + j] != value:
                    break
                end += 1
            evidence = None
            if value:
                for k in range(i, episode, -1):
                    if self.at(k)[j + 1] == self.at(k - 1)[j + 1] == value:
                        evidence = [k - 1, k]
                        break
            out[field] = dict(
                observation=labels[row[1 + j]],
                inferred=labels[value] if value else None,
                valid_from=start if start > episode or origin is not None else None,
                invalidated_at=end if end < n else None,
                supports=evidence,
                images=[self.evidence(k) is not None for k in evidence or []],
            )
        return dict(
            source=src.rstrip(b"\0").decode(),
            ordinal=i,
            ms=row[0],
            episode_start=origin,
            image_live=self.evidence(i) is not None,
            fields=out,
        )
