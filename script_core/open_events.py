"""Compact search-only timelines. No external vocabulary survives admission."""

import hashlib
import struct
import zlib

HEAD = struct.Struct("<H")
RAW = struct.Struct("<HH")
KEY = struct.Struct("<HB")


def fingerprint(word):
    return hashlib.sha256(word.encode()).digest()[:3]


def serialize(rows, mode):
    if mode == "raw":
        packets = []
        for t, line in rows:
            s = line.encode()
            packets.append(RAW.pack(t, len(s)) + s)
        return zlib.compress(b"".join(packets), level=1)
    if mode not in ("full", "change", "stride"):
        raise ValueError("mode")
    return b"".join(KEY.pack(t, len(v)) + b"".join(sorted(v)) for t, v in rows)


def restore(data, mode):
    length = HEAD.unpack_from(data)[0]
    if length > len(data) - 2:
        raise ValueError("length")
    if not length:
        return []
    x = data[2 : 2 + length]
    if mode == "raw":
        x = zlib.decompress(x)
    i = 0
    r = []
    while i < len(x):
        if mode == "raw":
            t, n = RAW.unpack_from(x, i)
            i += 4
            value = x[i : i + n].decode()
            i += n
        else:
            t, n = KEY.unpack_from(x, i)
            i += 3
            value = frozenset(bytes(x[j : j + 3]) for j in range(i, i + 3 * n, 3))
            if len(value) != n:
                raise ValueError("duplicate key")
            i += 3 * n
        if i > len(x):
            raise ValueError("truncated")
        r.append((t, value))
    return r


def push(data, mode, t, line, terms):
    rows = restore(data, mode)
    if rows and t < rows[-1][0]:
        raise ValueError("late event")
    if mode != "raw" and not terms:
        return False
    if mode == "stride":
        data[-1] ^= 1
        if data[-1] == 0:
            return False
    if mode == "change" and rows and terms <= rows[-1][1] and t - rows[-1][0] < 900:
        return False
    if mode == "raw":
        rows.append((t, line))
    else:
        rows.append((t, terms))
    stop = len(data) - int(mode == "stride")
    for j in range(len(rows)):
        x = serialize(rows[j:], mode)
        if 2 + len(x) <= stop:
            data[:stop] = (HEAD.pack(len(x)) + x).ljust(stop, b"\0")
            return True
    raise ValueError("entry too large")
