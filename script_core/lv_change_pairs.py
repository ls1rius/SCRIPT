"""Commit two timestamps at confirmed field replacements while retaining the large grid."""

import struct
from script_core.lv_mixed import (
    Mixed,
    LOG,
    META,
    FULL,
    SIZE,
    HEAD,
    HEADER,
    PACKED,
    pos,
    change,
    spread,
    update,
    classify,
    thumbnail,
    fit,
    LARGE,
    np,
)

ARMS = "HTR"
PAIRS = 10
SCRATCH = FULL + 2 * PAIRS


def encode(packet, key, ordinal):
    return struct.pack("<I", ordinal) + thumbnail(packet)[0] + key.tobytes()


class Paired(Mixed):
    __slots__ = ()

    def __init__(self, source, book, policy):
        if policy not in tuple(ARMS):
            raise ValueError("policy")
        super().__init__(source, book)
        self.log[:4] = b"CP1" + policy.encode()

    @property
    def policy(self):
        return chr(self.log[3])

    def used(self):
        return min(self.header[2], FULL) + 2 * min(PAIRS, self.info[2])

    def live_slots(self):
        mapping = {}
        for j in range(self.used()):
            mapping.setdefault(self.ordinal(j), j)
        return mapping

    def locate(self, i):
        return next((j for j in range(self.used()) if self.ordinal(j) == i), None)

    def push(self, packet, key, matrix, *, small=None, large=None):
        closed, w, pairs, updates = self.info
        magic, src, n, prior = self.header
        if closed or n >= 2**32 or key.shape != (768,) or key.dtype != np.int8:
            raise ValueError("input")
        prev = self.at(n - 1) if n else None
        ms = HEADER.unpack_from(packet)[0]
        if n and prev[0] >= ms:
            raise ValueError("time")
        if small is None:
            small = encode(packet, key, n)
        if struct.unpack_from("<II", small) != (n, ms):
            raise ValueError("wrong arrival")
        bits = np.packbits(key >= 0).tobytes()
        jump = (
            (int.from_bytes(bits, "big") ^ int.from_bytes(prior, "big")).bit_count()
            if n
            else 0
        )
        raw = classify(key, matrix)
        state, reset = update(prev, raw, jump)
        victim = change(n, FULL)
        if victim is not None:
            dest = n if n < FULL else self.locate(victim)
            if large is None:
                large = fit(packet, LARGE).ljust(LARGE, b"\0") + key.tobytes()
            if HEADER.unpack_from(large)[0] != ms:
                raise ValueError("wrong packet")
            self.slot(dest)[:] = struct.pack("<I", n) + large
            w += 1
        if not reset:
            switched = [
                j
                for j in range(2, 5)
                if state[j] and prev[6 + j] and state[j] != prev[6 + j]
            ]
            if switched:
                j = switched[0]
                old = {
                    "H": SCRATCH + j - 2,
                    "T": SCRATCH + 3 + n % 2,
                    "R": SCRATCH + 3 + (n - 1) % 2,
                }[self.policy]
                a = FULL + 2 * (pairs % PAIRS)
                if (
                    not HEADER.unpack_from(self.slot(old), 4)[1]
                    or self.ordinal(old) >= n
                ):
                    raise ValueError("missing old")
                self.slot(a)[:] = self.slot(old)
                self.slot(a + 1)[:] = small
                pairs += 1
            for j in range(2, 5):
                if state[j] and raw[j] == prev[1 + j] == state[j]:
                    self.slot(SCRATCH + j - 2)[:] = small
                    updates += 1
        self.slot(SCRATCH + 3 + n % 2)[:] = small
        META.pack_into(self.images, 0, False, w, pairs, updates)
        PACKED.pack_into(
            self.log,
            pos(n),
            ms,
            *[(r << 4) | v for r, v in zip(raw, state)],
            jump,
            reset
        )
        HEAD.pack_into(self.log, 0, magic, src, n + 1, bits)

    def close(self):
        super().close()
        for j in range(SCRATCH, SCRATCH + 5):
            self.slot(j)[:] = bytes(len(self.slot(j)))

    @classmethod
    def restore(cls, b):
        if len(b) != SIZE:
            raise ValueError("size")
        obj = cls.__new__(cls)
        obj.log = bytearray(b[:LOG])
        obj.images = bytearray(b[LOG:])
        magic, _, n, prior = obj.header
        closed, w, count, updates = obj.info
        if (
            magic[:3] != b"CP1"
            or obj.policy not in ARMS
            or not min(n, FULL) <= w <= n
            or count > n
            or updates > 3 * n
        ):
            raise ValueError("header")
        if closed and (
            any(prior) or any(any(obj.slot(j)) for j in range(SCRATCH, SCRATCH + 5))
        ):
            raise ValueError("scratch")
        if sorted(obj.ordinal(j) for j in range(min(n, FULL))) != spread(n, FULL):
            raise ValueError("grid")
        for j in range(FULL, obj.used(), 2):
            if not obj.ordinal(j) < obj.ordinal(j + 1) < n:
                raise ValueError("invalid pair")
        return obj


def trace_pair(store, field, at, *, retrospective=False, images=False):
    from script_core.lv_transition import _trace

    if not store.info[0]:
        raise ValueError("not sealed")
    live = store.live_slots()
    item = _trace(store, field, at, live, retrospective)
    if images:
        for side in ("old", "new"):
            image = item[side] and item[side]["image"]
            if image:
                payload = store.slot(live[image["ordinal"]])[4:]
                ms, n = HEADER.unpack_from(payload)
                if ms != image["ms"] or not 0 < n <= len(payload) - 776:
                    raise ValueError("bad image")
                image["jpeg"] = bytes(payload[8 : 8 + n])
    return item
