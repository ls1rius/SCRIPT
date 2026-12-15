"""Variable-size causal retention whose first 192 records match spread192.

For any prefix, sort arrival indices by their reversed 32-bit binary value.
The first k sites, restored to chronological order, equal spread(n,k):
all multiples of the grid step precede the half-grid, then the extra sites
are ordered by the reversed bits of their half-grid index.

Keep the longest priority prefix that fits the byte cap. The first excluded
record can never be admitted later: the cost of all better records can
only grow. Its rank is sufficient to reject worse newcomers even when
some spare capacity is left. No JPEG is recovered after its eviction.
"""

import heapq
import io
import struct

from PIL import Image

from script_core.long_memory import CAPACITY, COUNT, HEIGHT, SLOT, WIDTH
from script_core.online_retention import spread

UINT_MAX = (1 << 32) - 1
HEADER = 8
assert HEADER + COUNT * (SLOT + 4) <= CAPACITY


def rank(index):
    if not 0 <= index < UINT_MAX:
        raise ValueError("index outside uint32 stream")
    return int(f"{index:032b}"[::-1], 2)


class NestedMemory:
    def __init__(self, capacity=CAPACITY):
        if not HEADER + SLOT + 4 <= capacity <= CAPACITY:
            raise ValueError("invalid byte cap")
        self.limit = capacity
        self.n = 0
        self.cutoff = UINT_MAX
        self.size = HEADER
        self.heap = []

    def push(self, encoded):
        length = struct.unpack_from("<I", encoded, 4)[0]
        if not 8 < 8 + length <= min(len(encoded), SLOT):
            raise ValueError("invalid packet")
        i = self.n
        r = rank(i)
        self.n += 1
        if r >= self.cutoff:
            return
        cost = 12 + length
        # Track the incoming observation as scratch. Evict before committing.
        while self.size + cost > self.limit:
            if r > -self.heap[0][0]:
                self.cutoff = r
                return
            negative, _, old = heapq.heappop(self.heap)
            self.cutoff = -negative
            self.size -= 4 + len(old)
        heapq.heappush(self.heap, (-r, i, encoded[: 8 + length]))
        self.size += cost

    def indices(self):
        return sorted(i for _, i, _ in self.heap)

    def save(self, path):
        if self.indices() != spread(self.n, len(self.heap)):
            raise ValueError("non-nested prefix")
        with path.open("xb") as f:
            f.write(struct.pack("<II", self.n, self.cutoff))
            for _, i, buf in sorted(self.heap, key=lambda x: x[1]):
                f.write(struct.pack("<I", i))
                f.write(buf)
        assert path.stat().st_size == self.size <= self.limit


def load_nested(path, decode=True):
    times, images, ids = [], [], []
    with path.open("rb") as f:
        n, cutoff = struct.unpack("<II", f.read(HEADER))
        while header := f.read(12):
            idx, millis, length = struct.unpack("<III", header)
            if not 0 < length <= SLOT - 8 or rank(idx) >= cutoff:
                raise ValueError("corrupt nested state")
            data = f.read(length)
            if len(data) != length:
                raise ValueError("truncated jpeg")
            ids.append(idx)
            times.append(millis / 1000)
            if decode:
                im = Image.open(io.BytesIO(data)).convert("RGB")
                assert im.size == (WIDTH, HEIGHT)
                images.append(im)
    assert path.stat().st_size <= CAPACITY
    assert ids == spread(n, len(ids)) and times == sorted(set(times))
    return n, times, images
