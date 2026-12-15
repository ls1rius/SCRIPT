"""Visual-token-constrained readout on a common ranked storage bank."""

import hashlib
import math


def allocation(key, uid, times, scores):
    if (
        len(scores) != 192
        or len(times) != 192
        or sorted(set(times)) != times
        or not all(math.isfinite(v) for v in scores)
    ):
        raise ValueError("invalid ranking")
    ranked = sorted(range(192), key=lambda i: (-scores[i], i))[:48]
    random_high = set(
        sorted(
            range(1, 33),
            key=lambda r: hashlib.sha256(
                f"read-res-v1/{key}/{uid}/{r}".encode()
            ).digest(),
        )[:8]
    )
    plans = [
        ("high16", 16, set(range(1, 17))),
        ("mixed32", 32, set(range(1, 9))),
        ("random32", 32, random_high),
        ("low48", 48, set()),
    ]
    sites = {}
    sizes = {}
    for name, n, high in plans:
        seq = sorted(
            (times[i], 84 if j in high else 28) for j, i in enumerate(ranked[:n], 1)
        )
        sites[name] = [t for t, _ in seq]
        sizes[name] = [c for _, c in seq]
        assert sum(sizes[name]) == 1344
    return sites, sizes
