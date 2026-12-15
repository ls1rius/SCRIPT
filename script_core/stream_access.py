"""Label-free access to a sealed prefix of a per-arrival visual index."""

import numpy as np


def route(keys, text, stored, base, other, limit=16):
    keys = np.asarray(keys, dtype=float)
    assert len(keys) >= limit and text.shape[1] == 5 and len(set(stored)) == len(stored)
    assert (
        all(len(set(b)) == limit and set(b) <= set(stored) for b in base)
        and min(stored) >= 0
        and max(stored) < len(keys)
    )
    assert np.all(np.isfinite(keys)) and np.all(np.linalg.norm(keys, axis=1) > 0)
    scores = keys @ np.asarray(text, dtype=float).reshape(-1, keys.shape[1]).T
    scores /= np.linalg.norm(keys, axis=1)[:, None]
    scores /= np.linalg.norm(text, axis=2).ravel()
    z = (scores - scores.mean(axis=0)) / scores.std(axis=0).clip(1e-9)
    assert np.all(np.isfinite(z))
    z = z.reshape(len(keys), len(text), 5).transpose(0, 2, 1)
    q = z[:, 0]
    options = z[:, 1:]
    best = options.max(axis=1)

    def rank(x):
        return np.argsort(-x, kind="stable")[:limit].tolist()

    peaks = [rank(q[:, j] + 0.5 * best[:, j]) for j in range(len(text))]
    result = []
    for j, seq in enumerate(peaks):
        high = options[stored, :, j].max(0)
        witnesses = []
        for i in seq:
            if i in stored:
                continue
            r = options[i, :, j]
            a = int(r.argmax())
            if (r == r[a]).sum() == 1 and r[a] - high[a] >= 0.5:
                witnesses.append([i, a, float(r[a] - high[a])])
        trigger = len({w[1] for w in witnesses}) >= 2
        result.append(
            dict(
                E=list(base[j]),
                D=rank(q[:, j]),
                M=seq,
                U=np.linspace(0, len(keys) - 1, limit).round().astype(int).tolist(),
                X=rank(q[:, j] + 0.5 * best[:, other[j]]),
                trigger=trigger,
                witnesses=witnesses,
                extra=len(set(seq) - set(stored)),
            )
        )
    return result
