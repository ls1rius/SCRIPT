"""Self-contained UTF-8 timeline with a choice of exact codecs."""

import struct
import zlib

COUNT = struct.Struct("<H")
CELL = struct.Struct("<IHH")


def encode(rows, mode):
    text = bytearray()
    entries = bytearray()
    ids = {}
    for time, noun, verb in rows:
        fields = [noun.encode(), verb.encode()]
        if not all(fields) or any(len(w) > 65535 for w in fields):
            raise ValueError("field")
        if mode == "table":
            for word in fields:
                if word not in ids:
                    ids[word] = len(ids)
                    text.extend(COUNT.pack(len(word)) + word)
            entries.extend(CELL.pack(time, *[ids[w] for w in fields]))
        else:
            entries.extend(CELL.pack(time, *map(len, fields)))
            entries.extend(b"".join(fields))
    if mode == "table":
        return COUNT.pack(len(ids)) + text + entries
    if mode == "raw":
        return entries
    if mode == "zlib":
        return zlib.compress(entries, level=1)
    raise ValueError("codec")


def decode(data, mode):
    size = COUNT.unpack_from(data)[0]
    if not size:
        return []
    if size + 2 > len(data):
        raise ValueError("bad payload")
    v = data[2 : 2 + size]
    if mode == "zlib":
        v = zlib.decompress(v)
    j = 0
    table = []
    if mode == "table":
        n = COUNT.unpack_from(v)[0]
        j += 2
        for _ in range(n):
            length = COUNT.unpack_from(v, j)[0]
            j += 2
            if not length or j + length > len(v):
                raise ValueError("symbol")
            table.append(v[j : j + length].decode())
            j += length
    elif mode not in ("raw", "zlib"):
        raise ValueError("mode")
    out = []
    while j < len(v):
        t, a, b = CELL.unpack_from(v, j)
        j += CELL.size
        if mode == "table":
            if max(a, b) >= len(table):
                raise ValueError("unknown symbol")
            out.append((t, table[a], table[b]))
        else:
            if not min(a, b) or j + a + b > len(v):
                raise ValueError("field length")
            out.append((t, v[j : j + a].decode(), v[j + a : j + a + b].decode()))
            j += a + b
    return out


def append(data, mode, event):
    past = decode(data, mode)
    if past and past[-1][0] > event[0]:
        raise ValueError("late event")
    rows = past + [event]
    for j in range(len(rows)):
        x = encode(rows[j:], mode)
        if len(x) + 2 <= len(data):
            data[:] = (COUNT.pack(len(x)) + x).ljust(len(data), b"\0")
            return
    raise ValueError("event does not fit")
