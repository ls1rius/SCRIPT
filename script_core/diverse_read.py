"""Greedy set retrieval from a chronological bounded key bank."""

import numpy as np


def kernels(keys, times):
    k = np.asarray(keys, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if (
        k.ndim != 2
        or len(k) < 2
        or t.shape != (len(k),)
        or not np.isfinite(k).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("invalid key bank")
    norm = np.linalg.norm(k, axis=1, keepdims=True)
    gap = np.diff(t)
    if np.any(norm == 0) or np.any(gap <= 0):
        raise ValueError("zero norm or nonchronological bank")
    unit = k / norm
    vis = unit @ unit.T
    time = np.exp(-np.abs(t[:, None] - t[None, :]) / (3 * np.median(gap)))
    return vis, time


def regularize(kernel):
    matrix = 0.95 * kernel
    np.fill_diagonal(matrix, 1.0)
    return matrix


def select(scores, matrix, weights, count=16):
    """Return one greedy prefix per query and weight via incremental Cholesky."""
    s = np.asarray(scores, dtype=np.float64)
    k = np.asarray(matrix, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (
        s.ndim != 2
        or k.shape != (s.shape[1],) * 2
        or not 0 < count <= s.shape[1]
        or w.ndim != 1
        or not len(w)
        or (w < 0).any()
    ):
        raise ValueError("bad dimensions or weights")
    if (
        not all(np.isfinite(v).all() for v in (s, k, w))
        or not np.allclose(k, k.T)
        or not np.allclose(k.diagonal(), 1.0)
    ):
        raise ValueError("bad scores or correlation")
    z = (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), 1.0e-12)
    z = np.repeat(z, len(w), axis=0)
    strength = np.tile(w, len(s))[:, None]
    m, n = z.shape
    idx = np.arange(m)
    chosen = np.empty((m, count), dtype=np.int32)
    residual = np.ones_like(z)
    factors = np.empty((m, count, n), dtype=float)
    for step in range(count):
        # Do not take the logarithm of the zero pivots of selected rows.
        gain = z + strength * np.log(np.maximum(residual, 1.0e-15))
        pivot = chosen[:, step] = gain.argmax(axis=1)
        if step + 1 == count:
            break
        denom = residual[idx, pivot]
        if (denom <= 1.0e-12).any():
            raise ValueError("degenerate pivot")
        C = factors[:, :step]
        update = (k[pivot] - np.einsum("ij,ijk->ik", C[idx, :, pivot], C)) / np.sqrt(
            denom[:, None]
        )
        factors[:, step] = update
        residual -= update**2
        z[idx, pivot] = -np.inf
    return chosen.reshape(len(s), len(w), count)
