"""Single-step scene transitions and bounded episode counters for 4 Hz video."""

import numpy as np

from script_core.episode_retention import episode_sites
from script_core.long_memory import SLOT

BINS = 64
K = 192
MAX_BYTES = K * (SLOT + 4) + 4 + K * 4 + BINS * 2


def signature(image):
    # 49 x 84 RGB samples; 64 counters fit exactly into 128 bytes.
    if image.shape != (196, 336, 3) or image.dtype != np.uint8:
        raise ValueError("expected RGB8 336x196")
    x = image[2::4, 2::4] >> 6
    index = x[:, :, 0] * 16 + x[:, :, 1] * 4 + x[:, :, 2]
    return np.bincount(index.ravel(), minlength=BINS).astype(np.uint16)


def distances(left, right):
    return np.abs(left.astype(np.int32) - right).sum(axis=-1) / (2 * 49 * 84)


def segments(candidates, n):
    """Index replay of a four-second refractory period. Stop splitting at K."""
    starts = [0]
    for i in candidates:
        if i - starts[-1] >= 16:
            starts.append(int(i))
            if len(starts) == K:
                break
    return [b - a for a, b in zip(starts, starts[1:] + [n])]


class CutMemory:
    """Reference implementation. Indices stand in for fixed-size JPEG payloads."""

    def __init__(self, threshold):
        self.previous = None
        self.threshold = threshold
        self.sizes = []

    def push(self, image):
        h = signature(image)
        if self.previous is None or (
            len(self.sizes) < K
            and self.sizes[-1] >= 16
            and distances(self.previous, h) >= self.threshold
        ):
            self.sizes.append(0)
        self.sizes[-1] += 1
        self.previous = h
        return episode_sites(self.sizes, K)
