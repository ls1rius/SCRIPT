"""Query-time suppression of redundant directions in a sealed key bank."""

import numpy as np


def agreement(labels):
    x = np.asarray(labels)
    pair = (x[:, None, :] == x[None, :, :]) & (x[:, None, :] != 0)
    w = pair.mean(axis=2)
    np.fill_diagonal(w, 1.0)
    return w


def transform(keys, labels=None):
    z = keys.astype(np.float64)
    z -= z.mean(axis=0)
    g = z @ z.T
    scale = g.diagonal().mean()
    if scale < 1e-14:
        return np.eye(len(keys))
    g /= scale
    if labels is not None:
        g *= agreement(labels)
    eig, base = np.linalg.eigh(g)
    if eig[0] < -1e-8:
        raise ValueError("indefinite kernel")
    return (base / np.sqrt(1.0 + eig)) @ base.T


def select(base, scores, n=8):
    if not 0 <= n <= 16 or len(base) < 16:
        raise ValueError("budget")
    keep = list(base[:n])
    order = np.argsort(-scores, kind="stable")
    return np.array(keep + [i for i in order if i not in keep][: 16 - n])
