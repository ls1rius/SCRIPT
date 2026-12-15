"""Streaming top two distinct transition blocks with a bounded action journal."""

import json, math, struct
from script_core.twin_edge import INFO, WIDTH, YUV

HEAD = struct.Struct("<4s48scB?QQ96s")
CAP = 2048
EVENT = struct.Struct("<dHBH")
BOOK = 2048
MODEL = 33 * 768 * 4
LOG = HEAD.size + BOOK + MODEL
BASE = LOG + CAP * EVENT.size
SIZE = BASE + 3 * WIDTH
assert SIZE <= 512 * 1024


def slot(i):
    return BASE + i * WIDTH


class Small:
    __slots__ = ("data",)

    def __init__(self, source, policy, step, book, model):
        if (
            not 0 < len(source.encode()) <= 48
            or policy not in ("P", "D")
            or step not in (2, 4)
            or len(book) > BOOK
            or len(model) != MODEL
            or len(json.loads(book)["prompts"]) != 33
        ):
            raise ValueError("config")
        self.data = bytearray(SIZE)
        HEAD.pack_into(
            self.data,
            0,
            b"SML1",
            source.encode(),
            policy.encode(),
            step,
            False,
            0,
            0,
            b"",
        )
        self.data[HEAD.size : HEAD.size + len(book)] = book
        self.data[HEAD.size + BOOK : LOG] = model

    @property
    def header(self):
        return HEAD.unpack_from(self.data)

    def info(self, j):
        return INFO.unpack_from(self.data, slot(j))

    def slots(self):
        _, _, _, step, _, n, _, _ = self.header
        return range(min(2, (max(0, n - 1) + step - 1) // step))

    def at(self, i):
        n = self.header[5]
        if not max(0, n - CAP) <= i < n:
            raise LookupError("expired or future")
        return EVENT.unpack_from(self.data, LOG + (i % CAP) * EVENT.size)

    def version(self, i=None):
        _, src, _, _, _, n, _, _ = self.header
        if i is None:
            i = n - 1
        t, jump, a, length = self.at(i)
        earliest = max(0, n - CAP)
        first = i - length + 1
        end = next((k for k in range(i + 1, n) if self.at(k)[2] != a), None)
        sites = [self.info(j)[0] for j in self.slots()]
        return dict(
            source=src.rstrip(b"\0").decode(),
            ordinal=i,
            time=t,
            jump=jump,
            action_proxy=a,
            prompt=json.loads(self.data[HEAD.size : HEAD.size + BOOK].rstrip(b"\0"))[
                "prompts"
            ][a],
            start=first if first >= earliest and length < 65535 else None,
            invalidated_at=end,
            live=i in sites,
            supports=sorted(k for k in sites if max(earliest, first) <= k <= i),
        )

    def push(self, t, image, key, label):
        magic, src, mode, step, closed, n, w, previous = self.header
        if (
            closed
            or not math.isfinite(t)
            or t < 0
            or len(key) != 96
            or len(image) != YUV
            or not 0 <= label < 33
        ):
            raise ValueError("input")
        jump = 0
        run = 1
        if n:
            last, _, a, length = self.at(n - 1)
            if t <= last:
                raise ValueError("time")
            if a == label:
                run = min(length + 1, 65535)
            jump = (
                int.from_bytes(previous, "big") ^ int.from_bytes(key, "big")
            ).bit_count()
            source = n - 1
            block = source // step
            filled = list(self.slots())
            dest = next((j for j in filled if self.info(j)[3] // step == block), None)
            if dest is None:
                dest = (
                    len(filled)
                    if len(filled) < 2
                    else min(filled, key=lambda j: (self.info(j)[2], -self.info(j)[3]))
                )
            if dest == len(filled) or jump > self.info(dest)[2]:
                i, stamp, pixels = (
                    (source, last, memoryview(self.data)[slot(2) + INFO.size :])
                    if mode == b"P"
                    else (n, t, image)
                )
                INFO.pack_into(self.data, slot(dest), i, stamp, jump, source)
                self.data[slot(dest) + INFO.size : slot(dest + 1)] = pixels
                w += 1
        EVENT.pack_into(self.data, LOG + n % CAP * EVENT.size, t, jump, label, run)
        INFO.pack_into(self.data, slot(2), n, t, 0, n)
        self.data[slot(2) + INFO.size :] = image
        HEAD.pack_into(self.data, 0, magic, src, mode, step, False, n + 1, w, key)

    def close(self):
        magic, src, mode, step, closed, n, w, _ = self.header
        if closed:
            raise ValueError("closed")
        self.data[slot(2) :] = bytes(WIDTH)
        HEAD.pack_into(self.data, 0, magic, src, mode, step, True, n, w, b"")

    def read(self):
        if not self.header[4]:
            raise ValueError("open")
        return sorted(
            (self.info(j), bytes(self.data[slot(j) + INFO.size : slot(j + 1)]))
            for j in self.slots()
        )

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.data = bytearray(b)
        magic, src, mode, step, closed, n, w, key = obj.header
        if (
            magic != b"SML1"
            or mode not in (b"P", b"D")
            or step not in (2, 4)
            or w > n
            or (closed and (any(key) or any(b[slot(2) :])))
        ):
            raise ValueError("header")
        groups = set()
        for j in obj.slots():
            i, t, z, source = obj.info(j)
            if (
                source + 1 >= n
                or i != source + (mode == b"D")
                or source // step in groups
                or z > 768
            ):
                raise ValueError("slot")
            if i >= n - CAP and obj.at(i)[0] != t:
                raise ValueError("stale")
            groups.add(source // step)
        return obj
