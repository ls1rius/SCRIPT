"""Read EX16 checkpoints in reverse, without a persistent query cache."""

import struct
import numpy as np
from script_core.lv_expand import Expanded, COUNT, META, STRIDE
from script_core.lv_compact import BASE, CAP, ROW, STEP, FIRST, LAST, checkpoint, DTYPE
from script_core.lv_journal import Journal

FIELDS = 0xFFFFF
RESET = 1 << 30
ORD = struct.Struct("<I")


def unpack(word):
    return (
        word & 15,
        (word >> 4) & 15,
        (word >> 8) & 15,
        (word >> 12) & 15,
        (word >> 16) & 15,
    )


class Fast(Expanded):
    __slots__ = ()

    def at(self, i):
        n = self.header[2]
        first = max(0, n - CAP)
        if not first <= i < n:
            raise LookupError("expired")
        data = self.log
        ms, code = ROW.unpack_from(data, BASE + 8 * (i % CAP))
        current = code
        state = 0
        if not code & RESET:
            start = max(i - i % STEP, first)
            remaining = FIELDS
            j = i
            if i == n - 1:
                start = i
            while j > start and remaining and not current & RESET:
                j -= 1
                prev = ORD.unpack_from(data, BASE + 8 * (j % CAP) + 4)[0]
                diff = prev ^ current
                # One low bit per equal nibble, expanded to all four bits of that field.
                diff |= diff >> 2
                equal = (~(diff | (diff >> 1)) & 0x11111) * 15
                take = remaining & equal
                state |= take & current
                remaining ^= take
                current = prev
            if remaining and not current & RESET:
                addr = (
                    LAST
                    if i == n - 1
                    else FIRST if start == first else checkpoint(start)
                )
                state |= int.from_bytes(data[addr : addr + 3], "little") & remaining
        return (
            ms,
            *unpack(code),
            *unpack(state),
            (code >> 20) & 1023,
            (code >> 30) & 1,
        )

    def records(self):
        n = self.header[2]
        first = max(0, n - CAP)
        m = n - first
        out = np.empty(m, dtype=DTYPE)
        if not m:
            return out
        raw = np.frombuffer(self.log, "<u4", count=2 * CAP, offset=BASE).reshape(-1, 2)
        if first:
            raw = raw[np.arange(first, n) % CAP]
        out["ms"] = raw[:m, 0]
        code = raw[:m, 1]
        out["delta"] = (code >> 20) & 1023
        out["reset"] = code >> 30
        ordinal = np.arange(m, dtype=np.int32)
        first_state = self._checkpoint(FIRST)
        for j in range(5):
            field = out["raw"][:, j]
            field[:] = (code >> (4 * j)) & 15
            # Resets assign zero even if two raw observations agree.
            changed = out["reset"].astype(bool)
            changed[1:] |= field[1:] == field[:-1]
            last = np.maximum.accumulate(np.where(changed, ordinal, 0))
            values = np.where(out["reset"], 0, field)
            values[0] = first_state[j]
            out["state"][:, j] = values[last]
        return out

    def snapshot(self, i=None):
        return Journal.snapshot(_Query(self), i)


class _Query:
    """Private adapter for the metadata-only availability checks in Journal.snapshot."""

    __slots__ = ("bank", "header", "rows", "live")

    def __init__(self, bank):
        self.bank = bank
        self.header = bank.header
        self.rows = {}
        self.live = None

    def words(self):
        return self.bank.words()

    def at(self, i):
        if i not in self.rows:
            self.rows[i] = self.bank.at(i)
        return self.rows[i]

    def evidence(self, i):
        if self.live is None:
            data = self.bank.images.data
            self.live = {
                ORD.unpack_from(data, META.size + j * STRIDE)[0]: META.size
                + j * STRIDE
                + 4
                for j in range(min(COUNT, self.header[2]))
            }
        addr = self.live.get(i)
        if addr is None:
            return None
        if ORD.unpack_from(self.bank.images.data, addr)[0] != self.at(i)[0]:
            raise ValueError("broken link")
        return addr
