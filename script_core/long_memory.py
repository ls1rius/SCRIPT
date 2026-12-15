"""Fixed-size payloads for one-pass long-video QA. No question at write time."""

import io
import re
import struct

import numpy as np
from PIL import Image

from script_core.online_retention import spread

WIDTH, HEIGHT = 336, 196
PIXELS = WIDTH * HEIGHT * 3
CAPACITY = 16 * (PIXELS + 4) + 4
SLOT = 16384
COUNT = 192
assert COUNT * SLOT + 4 <= CAPACITY


def encode(image, millis):
    """JPEG data, length and actual time. Padding makes the bound auditable."""
    if image.size != (WIDTH, HEIGHT) or image.mode != "RGB":
        raise ValueError("RGB input shape")
    for q in (90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 1):
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=q, subsampling=2)
        data = buf.getvalue()
        if len(data) <= SLOT - 8:
            return (
                struct.pack("<II", millis, len(data))
                + data
                + bytes(SLOT - 8 - len(data))
            )
    raise ValueError("unencodable payload")


class Memory:
    def __init__(self, compressed):
        self.compressed = compressed
        self.limit = COUNT if compressed else 16
        self.n = 0
        self.slots = {}

    def push(self, image, millis):
        sites = spread(self.n + 1, self.limit)
        if self.n in sites:
            # Evict before committing the new slot. Only current-frame scratch is external.
            for j in self.slots.keys() - set(sites):
                del self.slots[j]
            self.slots[self.n] = (
                encode(image, millis)
                if self.compressed
                else struct.pack("<I", millis) + image.tobytes()
            )
        if list(self.slots) != sites:
            raise RuntimeError("evicted payload needed")
        self.n += 1

    def save(self, path):
        if len(self.slots) != self.limit:
            raise ValueError("unexpected short video")
        with path.open("xb") as f:
            f.write(struct.pack("<I", self.n))
            for slot in self.slots.values():
                f.write(slot)
        if path.stat().st_size > CAPACITY:
            raise ValueError("budget exceeded")


def load(path, compressed):
    count, size = (COUNT, SLOT) if compressed else (16, PIXELS + 4)
    assert path.stat().st_size == count * size + 4 <= CAPACITY
    images, times = [], []
    with path.open("rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        for _ in range(count):
            data = f.read(size)
            times.append(struct.unpack_from("<I", data)[0] / 1000)
            if compressed:
                length = struct.unpack_from("<I", data, 4)[0]
                images.append(
                    Image.open(io.BytesIO(data[8 : 8 + length])).convert("RGB")
                )
            else:
                images.append(Image.frombytes("RGB", (WIDTH, HEIGHT), data[4:]))
    assert sorted(set(times)) == times and all(
        x.size == (WIDTH, HEIGHT) for x in images
    )
    return n, times, images


def choose(scores, times):
    """One shared ranking. Compare global selection and stratification in time."""
    scores = np.asarray(scores)
    assert len(times) == len(scores) >= 16 and np.isfinite(scores).all()
    top = sorted(np.argsort(-scores, kind="stable")[:16].tolist())
    # If a window is empty use the nearest unused frame after filling populated bins.
    groups = np.minimum(15, (np.array(times) * 16 / (times[-1] + 1)).astype(int))
    strat, empty = [], []
    for b in range(16):
        region = np.flatnonzero(groups == b)
        if not len(region):
            empty.append(b)
            continue
        strat.append(int(region[scores[region].argmax()]))
    for b in empty:
        midpoint = (b + 0.5) * (times[-1] + 1) / 16
        strat.append(
            min(
                (j for j in range(len(times)) if j not in strat),
                key=lambda j: abs(times[j] - midpoint),
            )
        )
    strat.sort()
    return {"top": top, "strat": strat}


def interval(s):
    m = re.fullmatch(r"(\d+):(\d+)-(\d+):(\d+)", s)
    if not m:
        return None
    a, b, c, d = map(int, m.groups())
    lo, hi = 60 * a + b, 60 * c + d
    if lo > hi or max(b, d) >= 60:
        return None
    return lo, hi + 1
