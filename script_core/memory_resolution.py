"""Causal, byte-capped high/low resolution storage for the TwinPast replay."""

from script_core.online_retention import OnlineFrameBank, spread

LOW = (112, 196, 3)
HIGH = (196, 336, 3)
MAX_RGB = 16 * 196 * 336 * 3
TOKENS = {LOW: 28, HIGH: 84}


def allocation(n):
    # Partition on arrival: every fourth observation goes to the high bank.
    high = [4 * i for i in spread((n + 3) // 4, 8)]
    low = [4 * (i // 3) + i % 3 + 1 for i in spread(n - (n + 3) // 4, 24)]
    mixed = sorted(high + low)
    idx = {
        "low16": spread(n, 16),
        "low48": spread(n, 48),
        "mixed32": mixed,
        "mixed32_low": mixed,
    }
    sizes = {
        k: [84 if k == "mixed32" and i % 4 == 0 else 28 for i in v]
        for k, v in idx.items()
    }
    return idx, sizes


def shrink(image):
    from PIL import Image

    return image.resize((LOW[1], LOW[0]), Image.Resampling.BOX)


class ResolutionBank:
    """The incoming frame is immediately reduced or written at native replay size."""

    def __init__(self, mode):
        models = {
            "low16": (0, 16),
            "low48": (0, 48),
            "mixed32": (8, 24),
            "mixed32_low": (8, 24),
        }
        a, b = models[mode]
        self.banks = [OnlineFrameBank(b, LOW)]
        if a:
            self.banks.append(OnlineFrameBank(a, HIGH if mode == "mixed32" else LOW))
        self.n = 0
        self.payload_bytes = sum(bank.frames.nbytes for bank in self.banks)
        assert self.payload_bytes <= MAX_RGB

    def push(self, ts, frame):
        import numpy as np
        from PIL import Image

        bank = self.banks[int(len(self.banks) == 2 and self.n % 4 == 0)]
        if bank.frames.shape[1:] == LOW:
            frame = np.asarray(shrink(Image.fromarray(frame)))
        bank.push(ts, frame)
        self.n += 1

    def observations(self):
        return sorted(
            (t, view) for bank in self.banks for _, t, view in bank.observations()
        )


def detail_score(frame):
    """Estimate local intensity structure that the low-resolution copy loses."""
    import cv2
    import numpy as np
    from PIL import Image

    low = np.asarray(shrink(Image.fromarray(frame)))
    residual = cv2.absdiff(
        frame, cv2.resize(low, (336, 196), interpolation=cv2.INTER_LINEAR)
    )
    # Fixed area, no training, labels or future reference.
    blocks = residual.reshape(7, 28, 12, 28, 3).mean(axis=(1, 3, 4)).ravel()
    return float(np.partition(blocks, -8)[-8:].mean())


class QualityAllocation:
    """Allocate 8 full-size and 24 low-size slots on the same 32 timestamps.

    Arrival may replace a high slot. Demoted frames stay low forever.
    Only the incoming image and one conversion buffer are transient.
    """

    def __init__(self):
        self.n = 0
        self.high = {}
        self.active = set()

    def push(self, priority):
        i = self.n
        self.n += 1
        grid = set(spread(self.n, 32))
        if not grid <= self.active | {i}:
            raise AssertionError("retention cannot revive an evicted frame")
        self.active = grid
        for j in self.high.keys() - grid:
            del self.high[j]
        if i in grid:
            self.high[i] = priority
            if len(self.high) > 8:
                loser = min(self.high, key=lambda j: (self.high[j], -j))
                del self.high[loser]
        assert len(self.high) == min(8, self.n)

    def sizes(self):
        return [84 if i in self.high else 28 for i in sorted(self.active)]


def quality_replay(path, seed):
    import random

    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    methods = {
        "detail": QualityAllocation(),
        "lottery": QualityAllocation(),
        "oldest": QualityAllocation(),
    }
    rng = random.Random(seed)
    for j, frame in enumerate(arr):
        methods["detail"].push(detail_score(frame))
        methods["lottery"].push(rng.random())
        methods["oldest"].push(-j)
    idx = spread(len(arr), 32)
    sizes = {k: m.sizes() for k, m in methods.items()}
    sizes["low32"] = [28] * len(idx)
    return {k: idx for k in sizes}, sizes
