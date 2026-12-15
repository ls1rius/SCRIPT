"""Subtract a frozen generic question score without accessing other test queries."""

import numpy as np

from script_core.spaced_readout import permutation


def unit_keys(keys):
    x = np.asarray(keys, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("invalid keys")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero key")
    return x / norms


def center_scores(keys, scores, background):
    x = unit_keys(keys)
    s = np.asarray(scores, dtype=np.float64)
    mu = np.asarray(background, dtype=np.float64)
    if s.ndim not in (1, 2) or s.shape[-1] != len(x) or mu.shape != (x.shape[1],):
        raise ValueError("score or reference dimensions")
    if not np.isfinite(s).all() or not np.isfinite(mu).all():
        raise ValueError("nonfinite query")
    return s - x @ mu


def rankings(name, keys, scores, background, empty):
    if len(keys) != 192:
        raise ValueError("expected key8 bank")
    raw = np.asarray(scores, dtype=np.float64)
    full = center_scores(keys, raw, background)
    offset = unit_keys(keys) @ background
    tables = {
        "raw": raw,
        "center": full,
        "half": raw - 0.5 * offset,
        "empty": center_scores(keys, raw, empty),
        "permuted": raw - offset[permutation(name)],
    }
    return {
        k: np.argsort(-s, kind="stable", axis=-1)[..., :32] for k, s in tables.items()
    }


def shared_fraction(top, slots):
    """For each query, average its fraction of shared positions with all others."""
    t = np.asarray(top)
    if (
        t.ndim != 2
        or not np.issubdtype(t.dtype, np.integer)
        or t.size == 0
        or t.min() < 0
        or t.max() >= slots
        or (np.diff(np.sort(t, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("invalid selections")
    if len(t) == 1:
        return None
    freq = np.bincount(t.ravel(), minlength=slots)
    return (freq[t] - 1).mean(axis=1) / (len(t) - 1)
