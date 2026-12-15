"""Adjacent first-frame substitution with a shared 15-frame continuation."""

import math


def positions(times):
    if len(times) != 32 or not all(math.isfinite(x) for x in times):
        raise ValueError("expected 32 timestamps")
    if any(int(t) != int(times[0]) + i for i, t in enumerate(times)):
        raise ValueError("need consecutive seconds")
    context = list(times[3::2])
    return {"earlier": [times[1], *context], "later": [times[2], *context]}
