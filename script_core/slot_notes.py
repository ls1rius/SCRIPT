"""Per-frame observations stored in the JPEG padding of a Key8 archive."""

import math
import re
from collections import Counter

from script_core.packet_key8 import HEADER, ROOM, SMALL, Key8

STOP = {
    "the",
    "of",
    "to",
    "is",
    "in",
    "on",
    "at",
    "by",
    "as",
    "it",
    "and",
    "or",
    "from",
    "for",
    "has",
    "have",
    "had",
    "that",
    "with",
    "do",
    "does",
    "did",
    "this",
    "these",
    "those",
    "was",
    "were",
    "what",
    "where",
    "which",
    "how",
    "when",
    "who",
    "why",
    "whose",
    "there",
    "their",
    "they",
    "are",
    "he",
    "she",
    "his",
    "her",
    "video",
    "see",
    "seen",
    "shown",
    "show",
    "during",
    "after",
    "before",
}


def parse(text):
    fields = text.strip().strip("|").split("|")
    if len(fields) != 4:
        return None
    out = []
    for field in fields:
        field = re.sub(
            r"^(scene|objects?|subjects?|action|state|text|visible text)\s*:\s*",
            "",
            field.strip(),
            flags=re.IGNORECASE,
        )
        field = " ".join(field.split())
        out.append("" if field.lower() in {"none", "n/a", "unknown", "-"} else field)
    return out


def pack(fields, room):
    if len(fields) != 4 or room < 0:
        raise ValueError("bad slot")
    if room < 4:
        return bytes(room)
    parts = [b""] * 4
    left = room - 4
    words = [iter(f.split()) for f in fields]
    while any(words):
        for j, it in enumerate(words):
            if it is None:
                continue
            word = next(it, None)
            if word is None:
                words[j] = None
                continue
            extra = (b" " if parts[j] else b"") + word.encode()
            if len(extra) > left or len(parts[j]) + len(extra) > 255:
                words[j] = None
                continue
            parts[j] += extra
            left -= len(extra)
    return bytes(map(len, parts)) + b"".join(parts) + bytes(left)


def unpack(data):
    if len(data) < 4 and not any(data):
        return [""] * 4
    if 4 + sum(data[:4]) > len(data) or any(data[4 + sum(data[:4]) :]):
        raise ValueError("invalid field lengths or padding")
    pos = 4
    fields = []
    for size in data[:4]:
        fields.append(data[pos : pos + size].decode())
        pos += size
    return fields


def region(data, j):
    if not 0 <= j < 192:
        raise ValueError("bad slot index")
    start = 4 + j * SMALL
    _, n = HEADER.unpack_from(data, start)
    if not 0 < n <= ROOM - 8:
        raise ValueError("bad JPEG size")
    return slice(start + 8 + n, start + ROOM)


def restore(data):
    """Parse the only persisted state. Clear note regions to verify the original K."""
    clean = bytearray(data)
    notes = []
    for j in range(192):
        s = region(data, j)
        notes.append(unpack(data[s]))
        clean[s] = bytes(s.stop - s.start)
    bank = Key8.restore(bytes(clean))
    if bank.n < 192:
        raise ValueError("incomplete bank")
    return bank, notes


def words(text):
    return set(re.findall(r"[a-z0-9]{2,}", text.lower())) - STOP


def select(query, scores, notes):
    if len(notes) != 192 or len(scores) != 192 or not all(map(math.isfinite, scores)):
        raise ValueError("bad readout")
    order = sorted(range(192), key=lambda j: -scores[j])
    query = words(query)
    out = {"K": order[:16]}
    for size in (4, 3):
        docs = [words(" ".join(row[:size])) for row in notes]
        df = Counter(t for doc in docs for t in doc)
        weight = [
            math.fsum(math.log(193 / (1 + df[t])) for t in query & doc) for doc in docs
        ]

        def fuse(w):
            reranked = sorted(order[12:], key=lambda j: -w[j])
            return order[:12] + reranked[:4]

        if size == 4:
            out["hybrid"] = fuse(weight)
            out["shift"] = fuse(weight[96:] + weight[:96])
        else:
            out["no_text"] = fuse(weight)
    return out
