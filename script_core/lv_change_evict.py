"""Admit every replacement; choose which older evidence pair to retire."""

from script_core.lv_change_pairs import (
    Paired,
    FULL,
    PAIRS,
    SCRATCH,
    HEADER,
    HEAD,
    META,
    PACKED,
    update,
    classify,
    change,
    fit,
    LARGE,
    encode,
    pos,
    struct,
    np,
)
from script_core.lv_journal import CAP

ARMS = "GBE"


def loss(store, n, current, left, pairs):
    # Track pair ownership per live ordinal. A sentinel denotes a protected copy.
    owners = {}

    def add(i, k):
        owners.setdefault(i, set()).add(k)

    for j in range(min(FULL, n + 1)):
        add(store.ordinal(j), -1)
    for j, (x, y) in enumerate(pairs):
        add(x, j)
        add(y, j)
    add(left, -1)
    add(n, -1)
    counts = [0] * len(pairs)
    first = max(0, n + 1 - CAP)
    # Only changes with a live incoming endpoint can lose two-sided support.
    ends = {t for i in owners for t in (i, i + 1) if first < t <= n}
    for t in ends:
        before = store.at(t - 1)
        after = store.at(t) if t < n else current
        if after[-1]:
            continue
        for j in (2, 3, 4):
            x, y = before[6 + j], after[6 + j]
            if not x or not y or x == y:
                continue
            old = set()
            for i in range(t - 1, first, -1):
                r = store.at(i)
                if r[-1] or r[6 + j] != x:
                    break
                if r[1 + j] == store.at(i - 1)[1 + j] == x:
                    old.update(owners.get(i, ()))
                    old.update(owners.get(i - 1, ()))
            if not old:
                continue
            new = owners.get(t, set()) | owners.get(t - 1, set())
            for k in {next(iter(v)) for v in (old, new) if len(v) == 1}:
                if k >= 0:
                    counts[k] += 1
    return counts


def pair_victim(store, n, current, left):
    pairs = [(store.ordinal(j), store.ordinal(j + 1)) for j in range(FULL, SCRATCH, 2)]
    order = sorted(range(PAIRS), key=lambda j: pairs[j][1])
    ends = [-1] + [pairs[j][1] for j in order] + [n]
    counts = loss(store, n, current, left, pairs) if store.rule == "E" else [0] * PAIRS
    candidates = PAIRS if store.rule == "G" else PAIRS - 4

    def key(i):
        a, b, c = ends[i : i + 3]
        return counts[order[i]], (b - a) * (c - b), b

    return order[min(range(candidates), key=key)]


class History(Paired):
    __slots__ = ()

    def __init__(self, source, book, rule):
        if rule not in tuple(ARMS):
            raise ValueError("rule")
        super().__init__(source, book, "H")
        self.log[:4] = b"EV1" + rule.encode()

    def used(self):
        # End of pair region. Its base never depends on large-slot occupancy.
        return FULL + 2 * min(self.info[2], PAIRS)

    def active_slots(self):
        yield from range(min(FULL, self.header[2]))
        yield from range(FULL, self.used())

    def live_slots(self):
        mapping = {}
        for j in self.active_slots():
            mapping.setdefault(self.ordinal(j), j)
        return mapping

    def locate(self, i):
        return next((j for j in self.active_slots() if self.ordinal(j) == i), None)

    @property
    def rule(self):
        return chr(self.log[3])

    @classmethod
    def restore(cls, b):
        if b[:3] != b"EV1" or chr(b[3]) not in ARMS:
            raise ValueError("rule")
        obj = super().restore(b"CP1H" + b[4:])
        obj.log[:4] = b[:4]
        return obj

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
                old = SCRATCH + j - 2
                index = (
                    pairs
                    if pairs < PAIRS
                    else pair_victim(
                        self, n, (ms, *raw, *state, jump, reset), self.ordinal(old)
                    )
                )
                a = FULL + 2 * index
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
