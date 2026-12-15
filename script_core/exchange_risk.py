"""Predict the gain of each change along a fixed path of equal-cost readouts."""

import numpy as np

BUDGET = 16
FEATURES = (
    "cutoff",
    "max",
    "entropy",
    "fraction",
    "amount",
    *(
        side + "_" + item
        for side in ("drop", "add")
        for item in ("score", "percentile", "nearest", "within1", "within3", "neighbor")
    ),
)


def path(scores, hybrid):
    s = np.asarray(scores, dtype=float)
    if s.shape != (192,) or not np.isfinite(s).all():
        raise ValueError("need 192 finite scores")
    if (
        len(hybrid) != BUDGET
        or len(set(hybrid)) != BUDGET
        or not set(hybrid) <= set(range(len(s)))
    ):
        raise ValueError("need 16 distinct indices")
    order = np.argsort(-s, kind="stable")
    ranks = np.argsort(order)
    raw = order[:BUDGET].tolist()
    drop = [u for u in raw[::-1] if u not in hybrid]
    add = [u for u in hybrid if u not in raw]
    z = (s - s.mean()) / max(s.std(), 1e-12)
    p = np.exp(z - z.max())
    p /= p.sum()
    entropy = -np.dot(p, np.log(p)) / np.log(len(z))
    seen = set(raw)
    steps = [sorted(seen)]
    features = []

    def describe(u, retained):
        diff = [abs(k - u) for k in retained]
        return [
            z[u],
            ranks[u] / (len(s) - 1),
            min(16, min(diff)),
            sum(d <= 1 for d in diff),
            sum(d <= 3 for d in diff),
            max(z[i] for i in (u - 1, u + 1) if 0 <= i < len(z)),
        ]

    for j, (a, b) in enumerate(zip(drop, add, strict=True)):
        seen.remove(a)
        features.append(
            [
                z[raw[-1]],
                z.max(),
                entropy,
                j / len(drop),
                len(drop) / BUDGET,
                *describe(a, seen),
                *describe(b, seen),
            ]
        )
        seen.add(b)
        steps.append(sorted(seen))
    if seen != set(hybrid):
        raise AssertionError("incorrect endpoint")
    return np.array(steps), np.asarray(features, dtype=float).reshape(-1, len(FEATURES))


def fit(cases):
    # One unit of weight per question with a nonempty path.
    active = [(x, np.diff(np.asarray(y, dtype=float))) for x, y in cases if len(x)]
    if not active:
        raise ValueError("no exchanges")
    X, Y = map(np.concatenate, zip(*active, strict=True))
    w = np.concatenate([np.full(len(x), 1 / len(x)) for x, y in active])
    w /= w.sum()
    if (
        X.shape != (len(Y), len(FEATURES))
        or not np.isfinite(X).all()
        or not np.isfinite(Y).all()
    ):
        raise ValueError("invalid training table")
    center = w @ X
    scale = np.sqrt(w @ ((X - center) ** 2))
    scale[scale < 1e-10] = 1.0
    Z = (X - center) / scale
    intercept = float(w @ Y)
    coef = np.linalg.solve(
        Z.T @ (w[:, None] * Z) + 0.01 * np.eye(Z.shape[1]), Z.T @ (w * (Y - intercept))
    )
    return {
        "features": list(FEATURES),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "bias": intercept,
        "questions": len(active),
        "steps": len(w),
    }


def decide(model, X):
    if model["features"] != list(FEATURES) or not np.isfinite(X).all():
        raise ValueError("invalid readout features")
    delta = ((X - model["center"]) / model["scale"]) @ model["coef"] + model["bias"]
    return int(np.argmax(np.r_[0.0, np.cumsum(delta)])), delta.tolist()
