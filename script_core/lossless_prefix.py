"""Empirical lossless demand and independent replay of the fallback sizes."""

import numpy as np

from script_core.twin_pool import (
    BUDGET,
    COUNT,
    HEADER,
    LIMIT,
    SHAPE,
    YUV,
    decode,
    encode,
)

CODECS = ("plain", "residual", "either")


def green(x, restore=False):
    if x.shape != SHAPE or x.dtype != np.uint8:
        raise ValueError("expected RGB8")
    y = x.copy()
    op = np.add if restore else np.subtract
    for j in (0, 2):
        op(x[:, :, j], x[:, :, 1], out=y[:, :, j])
    return y


def lengths(x):
    raw = encode(x)
    residual = encode(green(x))
    assert np.array_equal(x, decode(raw))
    assert np.array_equal(x, green(decode(residual), True))
    return len(raw), len(residual)


def bounds(history, sizes, readout):
    need = {
        k: {"pooled": 0, "fixed": 0, "final": 0, "peak_n": 0, "over_limit_updates": 0}
        for k in CODECS
    }
    fallback = {
        k: {"peak": 0, "downgraded": 0, "prior_images": 0} for k in ("fixed", "pooled")
    }
    state = {k: {} for k in fallback}
    last = None
    for n, ids in enumerate(history, 1):
        assert 1 <= len(ids) <= 14 and len(set(ids)) == len(ids)
        if last == ids:
            continue
        if not set(ids) <= (set(last or ()) | {n - 1}):
            raise ValueError("reread")
        last = ids
        for i, tag in enumerate(CODECS):
            z = [sizes[j][i] if i != 2 else min(sizes[j]) for j in ids]
            used = COUNT.size + sum(z) + HEADER.size * len(ids)
            a = need[tag]
            if used > a["pooled"]:
                a["pooled"] = used
                a["peak_n"] = n
            a["over_limit_updates"] += int(used > BUDGET)
            a["fixed"] = max(a["fixed"], COUNT.size + 14 * (max(z) + HEADER.size))
        for k, r in fallback.items():
            current = {j: state[k][j] if j in state[k] else sizes[j][0] for j in ids}
            used = COUNT.size + sum(map(abs, current.values())) + HEADER.size * len(ids)
            for j in sorted(current, key=lambda j: (-current[j], j)):
                if (k == "fixed" and current[j] <= LIMIT) or (
                    k == "pooled" and used <= BUDGET
                ):
                    break
                assert current[j] > YUV
                used -= current[j] - YUV
                current[j] = -YUV
                r["downgraded"] += 1
                r["prior_images"] += int(j != n - 1)
            assert used <= BUDGET
            r["peak"] = max(r["peak"], used)
            state[k] = current
    for k, r in fallback.items():
        r["codes"] = [state[k][j] for j in readout]
    for i, tag in enumerate(CODECS):
        need[tag]["final"] = COUNT.size + sum(
            HEADER.size + (sizes[j][i] if i != 2 else min(sizes[j])) for j in readout
        )
    return need, fallback
