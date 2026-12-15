"""One representative per eight arrivals, with equal block admissions and full state journal."""

import struct
import numpy as np
from script_core.lv_edge import Store, HEAD as SHEAD, STRIDE, slot, COUNT, spread
from script_core.lv_journal import (
    Journal,
    HEAD,
    BASE,
    CAP,
    BOOK,
    DTYPE,
    update,
    classify,
    HEADER,
    SMALL,
    ROOM,
)

ARMS = "FCMPDAS"
BLOCK = 8
PACKED = struct.Struct("<I5BHB")
LOG = BASE + CAP * PACKED.size
SIZE = LOG + SHEAD.size + (COUNT + BLOCK) * STRIDE
assert SIZE <= 2**20


def pos(i):
    return BASE + i % CAP * PACKED.size


def choose(arm, rows, keys):
    m = len(rows)
    if m == 1 or arm == "F":
        return 0
    if arm == "C":
        return (m - 1) // 2
    if arm == "A":
        return next((i for i in range(1, m) if rows[i][0][3] != rows[i - 1][0][3]), 0)
    if arm == "S":
        return max(range(m), key=lambda i: rows[i][1:])
    if arm in "PD":
        return max(
            range(m - 1), key=lambda i: (keys[i] ^ keys[i + 1]).bit_count()
        ) + int(arm == "D")
    if arm != "M":
        raise ValueError("arm")
    return min(range(m), key=lambda i: sum((keys[i] ^ k).bit_count() for k in keys))


class Windows(Store):
    __slots__ = ()

    def __init__(self, arm):
        if arm not in tuple(ARMS):
            raise ValueError("arm")
        self.data = bytearray(SIZE - LOG)
        SHEAD.pack_into(self.data, 0, arm.encode(), False, 0, 0, 0)

    def commit_window(self, owner, n, g, w):
        m = n - g * BLOCK
        assert 1 <= m <= BLOCK
        desired = spread(g + 1, COUNT)
        if desired[-1] == g:
            if g < COUNT:
                dest = g
            else:
                retained = set(desired)
                dest = next(i for i in range(COUNT) if self.info(i)[1] not in retained)
            keys = []
            rows = []
            arm = self.header[0].decode()
            for j in range(m):
                idx, new, supported = self.info(COUNT + j)
                assert idx == g * BLOCK + j
                rows.append((owner.at(idx)[1:6], new, supported))
                x = np.frombuffer(self.payload(COUNT + j), np.int8, offset=ROOM)
                keys.append(int.from_bytes(np.packbits(x >= 0).tobytes(), "big"))
            winner = choose(arm, rows, keys)
            self.put(dest, g * BLOCK + winner, g, winner, self.payload(COUNT + winner))
            w += 1
        self.data[slot(COUNT) :] = bytes(BLOCK * STRIDE)
        return g + 1, w


class Local(Journal):
    __slots__ = ()

    def __init__(self, source, book, arm):
        if len(book) != BOOK or not 0 < len(source.encode()) <= 32:
            raise ValueError("source")
        self.log = bytearray(LOG)
        self.images = Windows(arm)
        HEAD.pack_into(self.log, 0, b"LOC1", source.encode(), 0, b"")
        self.log[HEAD.size : BASE] = book

    def at(self, i):
        n = self.header[2]
        if not max(0, n - CAP) <= i < n:
            raise LookupError("expired")
        ms, *fields, d, reset = PACKED.unpack_from(self.log, pos(i))
        return (ms, *(v >> 4 for v in fields), *(v & 15 for v in fields), d, reset)

    def records(self):
        n = self.header[2]
        return np.array(
            [
                (v[0], v[1:6], v[6:11], v[11], v[12])
                for v in (self.at(i) for i in range(max(0, n - CAP), n))
            ],
            dtype=DTYPE,
        )

    def push(self, packet, matrix):
        a, sealed, n, g, w = self.images.header
        if sealed or len(packet) != SMALL:
            raise ValueError("closed or invalid")
        magic, src, count, prior = self.header
        assert count == n
        previous = self.at(n - 1) if n else None
        ms = HEADER.unpack_from(packet)[0]
        if n and previous[0] >= ms:
            raise ValueError("time")
        key = np.frombuffer(packet, np.int8, offset=ROOM)
        code = np.packbits(key >= 0).tobytes()
        jump = (
            (int.from_bytes(code, "big") ^ int.from_bytes(prior, "big")).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(previous, raw, jump)
        old = previous[6:11] if n else (0,) * 5
        new = sum(v != 0 and v != u for v, u in zip(state, old))
        supported = (
            0
            if reset
            else sum(
                v != 0 and v == r == p for v, r, p in zip(state, raw, previous[1:6])
            )
        )
        self.images.put(COUNT + n % BLOCK, n, new, supported, packet)
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(r << 4) | v for r, v in zip(raw, state)],
            jump,
            reset
        )
        n += 1
        HEAD.pack_into(self.log, 0, magic, src, n, code)
        if not n % BLOCK:
            g, w = self.images.commit_window(self, n, g, w)
        SHEAD.pack_into(self.images.data, 0, a, False, n, g, w)

    def close(self):
        a, sealed, n, g, w = self.images.header
        if sealed:
            raise ValueError("closed")
        if n % BLOCK:
            g, w = self.images.commit_window(self, n, g, w)
        SHEAD.pack_into(self.images.data, 0, a, True, n, g, w)
        self.log[HEAD.size - 96 : HEAD.size] = bytes(96)

    def encode(self):
        assert len(self.log) + len(self.images.data) == SIZE
        return bytes(self.log) + bytes(self.images.data)

    @classmethod
    def restore(cls, buf):
        if len(buf) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(buf[:LOG])
        obj.images = Windows(buf[LOG : LOG + 1].decode())
        obj.images.data[:] = buf[LOG:]
        a, sealed, n, g, w = obj.images.header
        if (
            obj.header[0] != b"LOC1"
            or n != obj.header[2]
            or g != (n + 7 * sealed) // BLOCK
            or not min(g, COUNT) <= w <= g
        ):
            raise ValueError("header")
        return obj

    def evidence(self, i):
        _, _, n, g, _ = self.images.header
        if not 0 <= i < n:
            raise LookupError(i)
        for j in range(min(g, COUNT)):
            if self.images.info(j)[0] == i:
                return bytes(self.images.payload(j))
        return None
