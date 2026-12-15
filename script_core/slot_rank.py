"""A shared per-query softmax ranker for a bounded chronological bank."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

NAMES = (
    "score",
    "squared",
    "temporal_score",
    "visual_score",
    "centrality",
    "temporal_similarity",
    "visual_similarity",
    "score_centrality",
    "score_temporal_similarity",
    "score_visual_similarity",
)
REGULARIZATION = 0.01


def standardize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / np.maximum(
        1e-10, x.std(axis=-1, keepdims=True)
    )


def features(keys, scores):
    """Return query x slot x feature, with no sharing of statistics across queries."""
    k = np.asarray(keys, dtype=float)
    s = np.asarray(scores, dtype=float)
    if k.ndim != 2 or k.shape[0] != 192 or s.ndim != 2 or s.shape[1] != 192:
        raise ValueError("expected 192 slots")
    norm = np.linalg.norm(k, axis=1, keepdims=True)
    if not np.isfinite(k).all() or not np.isfinite(s).all() or np.any(norm == 0):
        raise ValueError("invalid bank")
    k = k / norm
    cos = k @ k.T
    i = np.arange(192)
    dist = np.abs(i[:, None] - i[None, :])
    adjacent = (dist == 1).astype(float)
    adjacent /= adjacent.sum(axis=1, keepdims=True)
    other = np.argsort(np.where(dist > 2, -cos, np.inf), axis=1, kind="stable")[:, :8]
    locality = (cos * adjacent).sum(axis=1)
    similarity = cos[i[:, None], other].mean(axis=1)
    central = (cos.sum(axis=1) - np.diag(cos)) / 191
    visual = standardize(np.stack([central, locality, similarity]))
    z = standardize(s)
    cols = [z, z * z, z @ adjacent.T, z[:, other].mean(axis=2)]
    cols.extend(np.broadcast_to(x, s.shape) for x in visual)
    cols.extend(x * z for x in visual)
    return np.stack(cols, axis=2)


def loss_grad(coef, x, y):
    logits = x @ coef
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    loss = -(y * log_probs).sum() / len(y) + REGULARIZATION * np.dot(coef, coef) / 2
    grad = np.einsum("qn,qnd->d", np.exp(log_probs) - y, x) / len(y)
    return float(loss), grad + REGULARIZATION * coef


def fit(x, positive):
    y = np.asarray(positive, dtype=float)
    if x.shape[:2] != y.shape or x.ndim != 3 or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid targets")
    active = y.sum(axis=1) > 0
    if not np.any(active):
        raise ValueError("all targets empty")
    y = y[active]
    y /= y.sum(axis=1, keepdims=True)
    res = minimize(
        loss_grad,
        np.zeros(x.shape[-1]),
        args=(x[active], y),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 500},
    )
    grad = float(np.abs(res.jac).max())
    if not res.success or grad > 1e-6:
        raise ArithmeticError((res.message, grad))
    return {
        "coef": res.x.tolist(),
        "n": len(y),
        "steps": int(res.nit),
        "gradient": grad,
        "loss": float(res.fun),
    }


def order(rows):
    return np.argsort(-np.asarray(rows), axis=-1, kind="stable")
