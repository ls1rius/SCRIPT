"""Candidate-level conditional ranking on retained images and finite state histories."""

import hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from script_core.lv_journal import CUTS


def split(keys):
    order = sorted(
        set(keys), key=lambda k: hashlib.sha256(("rankfit1/" + k).encode()).digest()
    )
    return {k: i % 5 for i, k in enumerate(order)}


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.all(norm > 0)
    return x / norm


def features(keys, queries, ids, records, book):
    keys, queries = keys.astype(float), queries.astype(float)
    z = queries @ keys.T / np.linalg.norm(keys, axis=1)
    order = np.argsort(-z, axis=1, kind="stable")
    cosine = z / np.linalg.norm(queries, axis=1, keepdims=True)
    q = (cosine - cosine.mean(1, keepdims=True)) / np.maximum(
        cosine.std(1, keepdims=True), 1e-8
    )
    gram = unit(keys) @ unit(keys).T
    np.fill_diagonal(gram, -np.inf)
    nn = np.argsort(-gram, axis=1, kind="stable")[:, :5]
    close = q[:, nn].mean(-1)
    loc = np.arange(len(ids))
    pair = np.abs(loc[:, None] - loc)
    adj = (pair == 1).astype(float)
    adj /= adj.sum(1, keepdims=True)
    local = q @ adj.T
    sim = gram[loc[:, None], nn].mean(1)
    t = records["ms"][ids] / records["ms"][-1]
    rank = np.argsort(order, axis=1)
    visual = dict(
        cos=q,
        logrank=np.log1p(rank),
        nearest=sim,
        density=(gram > 0.9).mean(1),
        near_score=close,
        adjacent_score=local,
        adjacent_sim=np.where(pair == 1, gram, 0).sum(1) * adj.max(1),
        cos_density=q * sim,
        position=t,
        edge=np.minimum(t, 1 - t),
        first=(loc == 0),
        last=(loc == len(ids) - 1),
    )
    state = {}
    idx = ids[:, None] + np.arange(-4, 5)
    valid = (idx >= 0) & (idx < len(records))
    ix = idx.clip(0, len(records) - 1)

    def avg(x):
        return (x * valid).sum(-1) / valid.sum(-1)

    state["reset_rate"] = avg(records["reset"][ix])
    state["change"] = avg(records["delta"][ix])
    aff = unit(queries) @ unit(book.astype(float)).T
    for j, (a, b) in enumerate(zip(CUTS, CUTS[1:])):
        r = records["raw"][:, j]
        v = records["state"][:, j]
        boundary = (records["reset"] != 0) | (v != np.roll(v, 1))
        version = boundary.cumsum()
        supported = (v > 0) & (v == r) & (v == np.roll(r, 1)) & (records["reset"] == 0)
        field = aff[:, a:b]
        field = field - field.mean(1, keepdims=True)
        field = np.column_stack([np.zeros(len(field)), field[:, 1:]])
        state[f"support{j}"] = avg(supported[ix])
        state[f"persistence{j}"] = avg(
            (version[ix] == version[ids, None]) & (v[ids, None] > 0)
        )
        state[f"frequency{j}"] = np.bincount(v)[v[ids]] / len(v)
        state[f"confirmed{j}"] = avg(field[:, v[ix]])
        state[f"observed{j}"] = avg(field[:, r[ix]])
    pack = lambda group: np.stack(
        [np.broadcast_to(x, z.shape) for x in group.values()], axis=-1
    )
    return order, pack(visual), pack(state), list(visual), list(state)


def transform(v, s, mode):
    assert mode in ("V", "S", "X")
    if mode == "V":
        return v
    return np.concatenate((v, s if mode == "S" else np.roll(s, 84, axis=1)), axis=2)


def fit(x, y):
    assert np.all(y.sum(1) > 0)
    x = x - x.mean(1, keepdims=True)
    scale = np.maximum(np.sqrt((x * x).mean((0, 1))), 1e-8)
    x /= scale
    target = y / y.sum(1, keepdims=True)
    flat = x.reshape(-1, x.shape[-1])

    def loss(w):
        a = (flat @ w).reshape(y.shape)
        logp = a - logsumexp(a, axis=1, keepdims=True)
        return (
            -(target * logp).sum() / len(y) + 0.005 * (w @ w),
            flat.T @ (np.exp(logp) - target).ravel() / len(y) + 0.01 * w,
        )

    opt = minimize(
        loss,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-7},
    )
    assert opt.success and np.max(np.abs(opt.jac)) < 1e-5
    return opt.x / scale, float(opt.fun)


def orders(x, w, base):
    scores = x @ w
    return np.take_along_axis(
        base,
        np.argsort(-np.take_along_axis(scores, base, axis=1), axis=1, kind="stable"),
        axis=1,
    )
