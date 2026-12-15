"""Single pass, independent byte-limited states for the 16/8-slot policies."""

from script_core.early_memory import advance
from script_core.image_slots import Slots
from script_core.online_retention import spread

PIXELS = 196 * 336 * 3
ARMS = ["spread16", "reverse", "plain", "plain_middle_rev", "spread8", "demand8"]


def indices(n, greedy):
    ref = spread(n, 16)
    if len(ref) != 16 or len(greedy) != 8:
        raise ValueError("too short")
    a = ref[:8]
    return {
        "spread16": ref,
        "reverse": ref[::-1],
        "plain": a,
        "plain_middle_rev": a[:1] + a[-2:0:-1] + a[-1:],
        "spread8": spread(n, 8),
        "demand8": greedy,
    }


class States:
    def __init__(self, pixels=PIXELS):
        self.banks = {
            key: Slots(k, pixels)
            for key, k in [("spread16", 16), ("spread8", 8), ("demand8", 8)]
        }
        self.count = 0

    def push(self, t, rgb):
        n = self.count + 1
        old = [i for i, _, _ in self.banks["demand8"].entries()]
        for key, k in [("spread16", 16), ("spread8", 8), ("demand8", 8)]:
            choice = advance(old, n) if key == "demand8" else spread(n, k)
            self.banks[key].push(t, rgb, choice)
        self.count = n

    def finish(self):
        retained = {}
        data = {}
        for name, b in self.banks.items():
            retained[name] = []
            for i, t, rgb in b.entries():
                retained[name].append(i)
                if i in data:
                    assert data[i] == (t, rgb)
                data[i] = (t, rgb)
        arms = indices(self.count, retained["demand8"])
        assert all(arms[k] == v for k, v in retained.items())
        ids = sorted(data)
        positions = {k: [ids.index(i) for i in seq] for k, seq in arms.items()}
        clocks = {k: sorted(v) for k, v in positions.items()}
        meta = {
            "observations": self.count,
            "ordinals": ids,
            "times": [data[i][0] for i in ids],
            "arms": positions,
            "clock": clocks,
            "untimed": ["plain", "plain_middle_rev"],
            "bank_bytes": {k: len(x.data) for k, x in self.banks.items()},
        }
        return meta, [data[i][1] for i in ids]
