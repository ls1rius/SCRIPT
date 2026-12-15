"""Fixed readouts from a cache of 192 entries with a dense 32-entry tail."""

import math


def select(times, scores):
    if (
        len(scores) != 192
        or len(times) != 192
        or any(not math.isfinite(v) for v in [*times, *scores])
    ):
        raise ValueError("invalid bank or score")
    if list(times) != sorted(set(times)) or any(
        int(times[-1]) - int(times[-1 - i]) != i for i in range(32)
    ):
        raise ValueError("expected a dense 32-entry tail in a chronological bank")
    order = sorted(range(192), key=lambda j: (-scores[j], j))
    recent = [j for j in order if j >= 160]
    mandatory = set(recent[:8])
    ids = {
        "global": order[:16],
        "last": list(range(176, 192)),
        "uniform": [160 + round(i * 31 / 15) for i in range(16)],
        "local": recent[:16],
        "floor8": recent[:8] + [j for j in order if j not in mandatory][:8],
    }
    return {name: [times[j] for j in sorted(v)] for name, v in ids.items()}
