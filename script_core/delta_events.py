"""Minute-scale lexical log with a self-contained dictionary and delta times."""

import struct
import zlib

HEAD = struct.Struct("<H")
MODES = ("full", "first", "second", "change")


def compress(rows):
    table = {}
    data = bytearray()
    prev = 0
    for t, terms in rows:
        if t < prev or t > 65535 or not terms:
            raise ValueError("record")
        gap = t - prev
        prev = t
        while gap >= 128:
            data.append(128 + gap % 128)
            gap >>= 7
        data.append(gap)
        if len(terms) > 255:
            return None
        data.append(len(terms))
        for token in sorted(terms):
            if not token or "\0" in token:
                raise ValueError("token")
            i = table.setdefault(token, len(table))
            if i >= 255:
                return None
            data.append(i)
    names = b"".join(s.encode() + b"\0" for s in table)
    return zlib.compress(bytes([len(table)]) + names + data, 1)


def unpack(buf):
    n = HEAD.unpack_from(buf)[0]
    if not n:
        return []
    if n > len(buf) - 2:
        raise ValueError("payload")
    raw = zlib.decompress(buf[2 : 2 + n])
    parts = raw[1:].split(b"\0", raw[0])
    if len(parts) != raw[0] + 1:
        raise ValueError("dictionary")
    table = [s.decode() for s in parts[:-1]]
    stream = parts[-1]
    rows = []
    t = i = 0
    while i < len(stream):
        shift = 0
        while True:
            v = stream[i]
            i += 1
            t += (v & 127) << shift
            if v < 128:
                break
            shift += 7
            if shift > 14:
                raise ValueError("delta")
        k = stream[i]
        i += 1
        terms = frozenset(table[j] for j in stream[i : i + k])
        if len(terms) != k or not k or t > 65535:
            raise ValueError("values")
        rows.append((t, terms))
        i += k
    return rows


def novel(old, entry):
    words = entry[1]
    prior = set().union(*(v for t, v in old[-4:]))
    return 2 * len(words - prior) >= len(words)


def ingest(buf, mode, t, terms):
    if len(buf) != 1024 or mode not in MODES:
        raise ValueError("state")
    if not terms:
        return None
    entry = (t, terms)
    limit = 1024
    if mode != "full":
        limit = 896
        if not buf[limit]:
            staging = compress([entry])
            buf[limit] = 1
            if staging is not None and len(staging) <= 125:
                buf[limit + 1 :] = (HEAD.pack(len(staging)) + staging).ljust(127, b"\0")
            return None
        pending = unpack(buf[limit + 1 :])
        if pending and (
            mode == "first"
            or mode == "change"
            and novel(unpack(buf[:limit]), pending[0])
        ):
            entry = pending[0]
        buf[limit:] = bytes(128)
    rows = unpack(buf[:limit]) + [entry]
    for j in range(len(rows)):
        x = compress(rows[j:])
        if x is not None and len(x) + 2 <= limit:
            buf[:limit] = (HEAD.pack(len(x)) + x).ljust(limit, b"\0")
            return entry
    raise ValueError("oversize observation")
