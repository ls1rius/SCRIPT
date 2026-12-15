"""Independent per-packet transcoding can be replayed after causal retention."""

import struct

from script_core.long_memory import COUNT, SLOT
from script_core.reserved_index import fit
from script_core.sealed_index import HEADER, decode, exact

LIMIT = 4 + 64 * SLOT
SMALL = (LIMIT - 4) // COUNT


def transcode(source, dest):
    quality = []
    with source.open("rb") as f, dest.open("xb") as w:
        w.write(exact(f, 4))
        for _ in range(COUNT):
            data = exact(f, SLOT)
            stamp, length = HEADER.unpack_from(data)
            if not 0 < length <= SLOT - HEADER.size:
                raise ValueError("bad original packet")
            original = data[: HEADER.size + length]
            packet = fit(original, SMALL)
            assert HEADER.unpack_from(packet)[0] == stamp
            w.write(packet.ljust(SMALL, b"\0"))
            quality.append([len(original), len(packet)])
        assert not f.read(1) and w.tell() <= LIMIT
    return quality


def load_small(path):
    times = []
    images = []
    with path.open("rb") as f:
        count = struct.unpack("<I", exact(f, 4))[0]
        for _ in range(COUNT):
            record = exact(f, SMALL)
            stamp, n = HEADER.unpack_from(record)
            if not 0 < n <= SMALL - HEADER.size or any(record[HEADER.size + n :]):
                raise ValueError("bad compact packet")
            images.append(decode(record[HEADER.size : HEADER.size + n]))
            times.append(stamp / 1000)
        assert not f.read(1) and count >= COUNT and times == sorted(set(times))
    return count, times, images
