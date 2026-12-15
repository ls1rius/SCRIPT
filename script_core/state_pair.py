"""Causal four-picture transition features for ranking one-second intervals."""

import struct

import cv2
import numpy as np

from script_core.long_memory import HEIGHT, SLOT, WIDTH

BLOCK = 18
GAP = 3
PHASES = BLOCK - GAP
COUNT = 30
FRAME = struct.Struct("<II")


def thumb(packet):
    if not 8 < len(packet) <= SLOT or FRAME.unpack_from(packet)[1] + 8 != len(packet):
        raise ValueError("invalid JPEG record")
    bgr = cv2.imdecode(np.frombuffer(packet, np.uint8, offset=8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("JPEG shape")
    return cv2.resize(bgr, (96, 56), interpolation=cv2.INTER_AREA)


def features(images):
    """Batched for offline fitting. Output row j reads only images j through j+3."""
    a = np.asarray(images)
    if (
        a.ndim != 4
        or a.shape[1:] != (56, 96, 3)
        or len(a) <= GAP
        or a.dtype != np.uint8
    ):
        raise ValueError("expected at least four 96x56 thumbnails")
    x = a.astype(np.float32)
    n = len(x) - GAP
    luma = x.mean(-1)
    grad = np.abs(np.diff(luma, axis=2, prepend=luma[:, :, :1])) + np.abs(
        np.diff(luma, axis=1, prepend=luma[:, :1, :])
    )

    def grid(v):
        return v.reshape(len(v), 4, 14, 4, 24).mean((2, 4))

    def summaries(v):
        return np.stack(
            [
                v.mean((1, 2)),
                v.std((1, 2)),
                v.max((1, 2)),
                v.min((1, 2)),
                v[:, 1:3, 1:3].mean((1, 2)),
                v[:, 2:, 1:3].mean((1, 2)),
                v[:, 0].mean(1),
            ],
            axis=1,
        )

    blocks = []
    for g in (grid(luma), grid(grad), grid(x.max(-1) - x.min(-1))):
        blocks.extend([summaries((g[:n] + g[3:]) / 2), summaries(abs(g[3:] - g[:n]))])
    motion = grid(np.abs(x[1:] - x[:-1]).mean(-1))
    total = motion[:n] + motion[1 : n + 1] + motion[2:]
    endpoint = grid(np.abs(x[3:] - x[:n]).mean(-1))
    for v in (
        motion[:n],
        motion[1 : n + 1],
        motion[2:],
        endpoint,
        total,
        endpoint / (total + 1),
        grid(abs(grad[3:] - grad[:n])),
    ):
        blocks.append(summaries(v))
    blocks.extend([endpoint.reshape(n, 16), total.reshape(n, 16)])
    return np.concatenate(blocks, axis=1), endpoint.mean((1, 2))


def overlaps(pnr, starts):
    """All arguments are in original 30 Hz frame units, except start in 3 Hz ticks."""
    f = np.asarray(pnr)
    s = np.asarray(starts) * 10
    return (s[..., None] < f) & (f <= s[..., None] + 10 * GAP)
