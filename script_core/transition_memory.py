"""Retention by causal local change on a dyadic 4 s grid."""

import hashlib
import struct

import numpy as np

from script_core.causal_cuts import distances, signature
from script_core.long_memory import CAPACITY, COUNT, SLOT, encode
from script_core.online_retention import spread

# Count, JPEG records, previous histogram and best score in the current block.
LIVE_LIMIT = 4 + COUNT * SLOT + 128 + 8
assert LIVE_LIMIT <= CAPACITY
MODES = ("first", "high", "low", "phase")


def phase(key, block):
    return hashlib.sha256(f"transition-lv-v1/{key}/{block}".encode()).digest()[-1] % 4


class TransitionMemory:
    """Parallel evaluation of independent policies. No reading another arm's state."""

    def __init__(self, key):
        self.key = key
        self.n = 0
        self.prev = None
        self.records = {m: {} for m in MODES}
        self.value = {}
        self.offset = 0

    def push(self, image, millis):
        block, i = divmod(self.n, 4)
        self.n += 1
        h = signature(np.asarray(image))
        delta = 0 if self.prev is None else float(distances(self.prev, h))
        self.prev = h
        if i == 0:
            sites = spread(block + 1, COUNT)
            for table in self.records.values():
                for j in table.keys() - set(sites):
                    del table[j]
            self.offset = phase(self.key, block)
            if block not in sites:
                return
            modes = MODES
        elif block == 0 or block not in self.records["first"]:
            return
        else:
            modes = []
            if delta > self.value["high"]:
                modes.append("high")
            if delta < self.value["low"]:
                modes.append("low")
            if i == self.offset:
                modes.append("phase")
        if modes:
            buf = encode(image, millis)
            for mode in modes:
                self.records[mode][block] = buf
                self.value[mode] = delta

    def serialize(self, mode):
        sites = list(self.records[mode])
        if len(sites) != COUNT or [4 * i for i in sites] != spread(self.n, COUNT):
            raise ValueError("mismatched block support")
        return struct.pack("<I", self.n) + b"".join(self.records[mode].values())
