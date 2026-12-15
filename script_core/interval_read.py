"""Bayes action for hitting an unknown contiguous set using a fixed number of points."""

import numpy as np


def posterior(scores, lengths):
    """Mass[a,b] is the probability of a closed interval of retained indices."""
    x = np.asarray(scores, dtype=np.float64)
    n = len(x)
    if x.shape != (n,) or not n or not np.isfinite(x).all():
        raise ValueError("invalid scores")
    if not lengths or any(
        not isinstance(k, int) or not 1 <= k <= n or not np.isfinite(v) or v <= 0
        for k, v in lengths.items()
    ):
        raise ValueError("invalid length histogram")
    # After subtracting the maximum, the exponential cannot overflow.
    z = (x - x.max()) / max(float(x.std()), 1e-12)
    prefix = np.r_[0.0, np.cumsum(np.exp(z))]
    mass = np.zeros((n, n))
    for length, count in lengths.items():
        starts = np.arange(n - length + 1)
        mass[starts, starts + length - 1] = (prefix[length:] - prefix[:-length]) * (
            count / (length * len(starts))
        )
    return mass / mass.sum()


def gains(mass):
    """Entry [i+1,j] counts intervals with i < start <= j <= end, with i=-1 allowed."""
    w = np.asarray(mass, dtype=np.float64)
    n = len(w)
    if (
        not n
        or w.shape != (n, n)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(np.tril(w, -1))
    ):
        raise ValueError("invalid interval mass")
    ends = w[:, ::-1].cumsum(axis=1)[:, ::-1]
    prefix = np.vstack((np.zeros(n), ends.cumsum(axis=0)))
    return np.triu(np.diag(prefix[1:])[None, :] - prefix[:-1])


def solve(mass, budget):
    """DP state is the rightmost selected point. Costs O(budget*n^2) time."""
    g = gains(mass)
    n = len(g)
    if not 1 <= budget <= n:
        raise ValueError("invalid read budget")
    # Transition from point i to a strictly later j.
    cost = np.full((n, n), -np.inf)
    low, high = np.triu_indices(n, 1)
    cost[low, high] = g[low + 1, high]
    best = g[0].copy()
    parents = []
    cols = np.arange(n)
    for _ in range(1, budget):
        step = best[:, None] + cost
        parent = step.argmax(axis=0)
        best = step[parent, cols]
        parents.append(parent)
    end = int(best.argmax())
    ids = [end]
    for parent in reversed(parents):
        ids.append(int(parent[ids[-1]]))
    return ids[::-1], float(best[end])


def hit_mass(mass, ids):
    w = np.asarray(mass)
    selected = np.zeros(len(w), dtype=int)
    selected[ids] = 1
    prefix = np.r_[0, selected.cumsum()]
    return float(w[(prefix[1:][None, :] - prefix[:-1, None]) > 0].sum())
