"""Exact symbolic event history, oldest-first. All stream state is in data."""

import struct
import zlib

COUNT = struct.Struct("<I")
LEN = struct.Struct("<H")
EVENT = struct.Struct("<IQQ")
PACKED = struct.Struct("<IBB")
WORD = struct.Struct("<Q")


def dictionary_payload(events):
    keys = {}
    words = {}
    records = bytearray()
    for t, k, w in events:
        i = keys.setdefault(k, len(keys))
        j = words.setdefault(w, len(words))
        if max(i, j) >= 255:
            return None
        records.extend(PACKED.pack(t, i, j))
    return (
        bytes([len(keys), len(words)])
        + b"".join(WORD.pack(v) for d in (keys, words) for v in d)
        + records
    )


def read_dictionary(data):
    if len(data) < 2:
        raise ValueError("symbol tables")
    a, b = data[0], data[1]
    j = 2 + (a + b) * 8
    if j > len(data) or (len(data) - j) % PACKED.size:
        raise ValueError("layout")
    symbols = [x for (x,) in WORD.iter_unpack(data[2:j])]
    out = []
    for t, u, v in PACKED.iter_unpack(data[j:]):
        if u >= a or v >= b:
            raise ValueError("bad symbol")
        out.append((t, symbols[u], symbols[a + v]))
    return out


class Log:
    __slots__ = ("codec", "data")

    def __init__(self, size, codec):
        if codec not in ("dictionary", "raw", "zlib") or not 64 <= size <= 65535:
            raise ValueError("configuration")
        self.data = bytearray(size)
        self.codec = codec

    @property
    def count(self):
        return COUNT.unpack_from(self.data)[0]

    def entries(self):
        n = self.count
        if not n:
            return []
        if self.codec == "raw":
            cap = (len(self.data) - 4) // EVENT.size
            return [
                EVENT.unpack_from(self.data, 4 + (i % cap) * EVENT.size)
                for i in range(max(n - cap, 0), n)
            ]
        length = LEN.unpack_from(self.data, 4)[0]
        if not 0 < length <= len(self.data) - 6:
            raise ValueError("payload length")
        buf = self.data[6 : 6 + length]
        if self.codec == "dictionary":
            return read_dictionary(buf)
        return list(EVENT.iter_unpack(zlib.decompress(buf)))

    def push(self, t, key, word):
        n = self.count
        if n == 2**32 - 1:
            raise OverflowError("counter")
        if not (0 <= t < 2**32 and 0 < key < 2**64 and 0 < word < 2**64):
            raise ValueError("record")
        if self.codec == "raw":
            cap = (len(self.data) - 4) // EVENT.size
            EVENT.pack_into(self.data, 4 + (n % cap) * EVENT.size, t, key, word)
        else:
            rows = self.entries() + [(t, key, word)]
            while rows:
                if self.codec == "dictionary":
                    buf = dictionary_payload(rows)
                else:
                    buf = zlib.compress(b"".join(EVENT.pack(*v) for v in rows), level=1)
                if buf is not None and len(buf) + 6 <= len(self.data):
                    break
                rows.pop(0)
            if not rows:
                raise ValueError("cannot hold one event")
            LEN.pack_into(self.data, 4, len(buf))
            self.data[6:] = buf.ljust(len(self.data) - 6, b"\0")
        COUNT.pack_into(self.data, 0, n + 1)
