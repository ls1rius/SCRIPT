"""Independent serialized writer for event and time policies."""

import numpy as np

from script_core.packet_key8 import Key8, SMALL, ROOM, HEADER, fit
from script_core.packet_stream import COUNTER
from script_core.sealed_index import DIM


def admit(i):
    # Partition earlier arrivals of smaller bit-reversed rank by the
    # least significant bit where they differ from i.
    earlier = 0
    while i:
        if i & 1:
            earlier += (i >> 1) + 1
            if earlier >= 192:
                return False
        i >>= 1
    return True


class MergeBank(Key8):
    __slots__ = ()

    def arrive(self, incoming, semantic):
        """One packet already fitted, with an int8 key. None on skipped steps."""
        i = self.n
        if admit(i) != (incoming is not None):
            raise ValueError("incorrect admission")
        if incoming is not None:
            if len(incoming) != SMALL:
                raise ValueError("bad packet")
            stamp = HEADER.unpack_from(incoming)[0]
            if (
                i
                and stamp
                <= HEADER.unpack_from(self.storage, 4 + (min(i, 192) - 1) * SMALL)[0]
            ):
                raise ValueError("stamp")
            end = min(i, 191)
            if i >= 192:
                times = np.ndarray(
                    (192,), dtype="<u4", buffer=self.storage, offset=4, strides=(SMALL,)
                )
                gap = np.diff(np.append(times, float(stamp)))
                if semantic:
                    x = np.vstack(
                        [
                            self.matrix(),
                            np.frombuffer(incoming, np.int8, DIM, offset=ROOM),
                        ]
                    ).astype(float)
                    prod = (x[1:] * x[:-1]).sum(axis=1)
                    norm = np.linalg.norm(x, axis=1)
                    gap *= 5 - 4 * np.clip(prod / (norm[1:] * norm[:-1]), -1, 1)
                remove = 1 + int(np.argmin(gap[1:] * gap[:-1]))
                start = 4 + remove * SMALL
                memoryview(self.storage)[start:-SMALL] = memoryview(self.storage)[
                    start + SMALL :
                ]
            self.storage[4 + end * SMALL : 4 + (end + 1) * SMALL] = incoming
        COUNTER.pack_into(self.storage, 0, i + 1)


def slot(packet, key):
    return fit(packet, ROOM).ljust(ROOM, b"\0") + key.tobytes()
