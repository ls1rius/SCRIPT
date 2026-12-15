"""Try lossless WebP only at the instant a green-difference PNG bank overflows."""

import cv2
import numpy as np

from script_core.lossless_prefix import green
from script_core.twin_pool import (
    BUDGET,
    COUNT,
    HEADER,
    YUV,
    PacketBank,
    decode,
    encode,
    rgb,
)

PNG = b"\x89PNG\r\n\x1a\n"


def restore(code, packet):
    if len(packet) != abs(code):
        raise ValueError("size")
    if code < 0:
        return rgb(code, packet)
    if packet.startswith(PNG):
        return green(decode(packet), True)
    if packet.startswith(b"RIFF") and packet[8:12] == b"WEBP":
        return decode(packet)
    raise ValueError("unsupported format")


def reduce_live(saved, pooled=True):
    if not pooled or len(saved) > 14:
        raise ValueError("14 pooled slots only")
    live = list(saved)
    used = COUNT.size + sum(HEADER.size + len(b) for i, t, c, b in live)
    events = []
    for lossy in [False, True]:
        if used <= BUDGET:
            break
        for pos in sorted(range(len(live)), key=lambda j: (-live[j][2], live[j][0])):
            if used <= BUDGET:
                break
            i, t, c, b = live[pos]
            if c <= 0 or (not lossy and not b.startswith(PNG)):
                continue
            im = restore(c, b)
            if lossy:
                assert c > YUV
                tmp = cv2.cvtColor(im, cv2.COLOR_RGB2YUV_I420).tobytes()
                code = -YUV
            else:
                ok, out = cv2.imencode(".webp", im, [cv2.IMWRITE_WEBP_QUALITY, 101])
                if not ok:
                    raise RuntimeError("WebP encoder")
                tmp = out.tobytes()
                code = len(tmp)
                assert np.array_equal(restore(code, tmp), im)
            events.append((i, c, code))
            if len(tmp) < c:
                used -= c - len(tmp)
                live[pos] = (i, t, code, tmp)
    assert used <= BUDGET
    return live, used, events


class RescueBank(PacketBank):
    __slots__ = ()
    decoder = staticmethod(restore)
    packer = staticmethod(reduce_live)

    def __init__(self):
        super().__init__(True)

    def arrive(self, t, x):
        from script_core.early_memory import demand

        blob = None
        if self.n in demand(self.n + 1):
            blob = encode(green(x))
            assert np.array_equal(x, restore(len(blob), blob))
        used, events = self.push(t, blob)
        return used, events, len(blob) if blob else 0
