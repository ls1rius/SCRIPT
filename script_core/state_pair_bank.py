"""A self-contained one-pass bank for rankers on four consecutive images."""

import math
import struct

from script_core.online_retention import spread
from script_core.state_pair import BLOCK, COUNT, FRAME, GAP, SLOT, features, thumb

HEAD = struct.Struct("<Id")
SIZE = HEAD.size + (2 * COUNT + GAP) * SLOT
assert SIZE <= 2**20


def block_count(n):
    return max(0, (n + BLOCK - 1 - GAP) // BLOCK)


def validate(packet):
    if not FRAME.size < len(packet) <= SLOT:
        raise ValueError("slot length")
    t, size = FRAME.unpack_from(packet)
    if size + FRAME.size != len(packet) or t % 1000:
        raise ValueError("corrupt packet")
    return t // 1000


def batch_score(model, packets):
    x, motion = features([thumb(p) for p in packets])
    return float(model.decision_function(x)[0]), float(motion[0])


class PairBank:
    """Only storage survives. The shared stateless model is passed at each push."""

    __slots__ = ("storage",)

    def __init__(self):
        self.storage = bytearray(SIZE)
        HEAD.pack_into(self.storage, 0, 0, -math.inf)

    def packet(self, i):
        off = HEAD.size + SLOT * i
        size = FRAME.size + FRAME.unpack_from(self.storage, off)[1]
        if not FRAME.size < size <= SLOT:
            raise ValueError("empty or truncated slot")
        return bytes(self.storage[off : off + size])

    def _put(self, i, buf):
        off = HEAD.size + SLOT * i
        self.storage[off : off + SLOT] = buf.ljust(SLOT, b"\0")

    @property
    def n(self):
        return HEAD.unpack_from(self.storage)[0]

    def read(self):
        output = []
        for j, block in enumerate(spread(block_count(self.n), COUNT)):
            a, b = self.packet(2 * j), self.packet(2 * j + 1)
            start, end = validate(a), validate(b)
            if not (
                start // BLOCK == end // BLOCK == block
                and end - start == GAP
                and end < self.n
            ):
                raise ValueError("inconsistent pair clock")
            output.append((a, b))
        return output

    def push(self, packet, scorer):
        n, best = HEAD.unpack_from(self.storage)
        if validate(packet) != n:
            raise ValueError("out-of-order packet")
        block, phase = divmod(n, BLOCK)
        if phase == 0:
            best = -math.inf
        score = None
        if phase >= GAP:
            keep = spread(block + 1, COUNT)
            if block in keep:
                inputs = [
                    self.packet(2 * COUNT + i % GAP) for i in range(n - GAP, n)
                ] + [packet]
                score = float(scorer(inputs))
                if not math.isfinite(score):
                    raise ValueError("nonfinite score")
                if phase == GAP and block >= COUNT:
                    previous = spread(block, COUNT)
                    (removed,) = set(previous) - set(keep)
                    offset = HEAD.size + 2 * SLOT * previous.index(removed)
                    end = HEAD.size + 2 * SLOT * COUNT
                    self.storage[offset : end - 2 * SLOT] = self.storage[
                        offset + 2 * SLOT : end
                    ]
                if score > best:
                    j = len(keep) - 1
                    self._put(2 * j, inputs[0])
                    self._put(2 * j + 1, packet)
                    best = score
        self._put(2 * COUNT + n % GAP, packet)
        HEAD.pack_into(self.storage, 0, n + 1, best)
        return score

    @classmethod
    def restore(cls, data):
        if len(data) != SIZE:
            raise ValueError("bank size")
        bank = cls()
        bank.storage[:] = data
        n, best = HEAD.unpack_from(data)
        if n > 4294968:
            raise ValueError("timestamp overflow")
        for i in range(max(0, n - GAP), n):
            if validate(bank.packet(2 * COUNT + i % GAP)) != i:
                raise ValueError("stale ring")
        bank.read()
        active = (
            n > 0
            and (n - 1) % BLOCK >= GAP
            and (n - 1) // BLOCK in spread(block_count(n), COUNT)
        )
        if not (math.isfinite(best) if active else best == -math.inf):
            raise ValueError("corrupt running maximum")
        return bank
