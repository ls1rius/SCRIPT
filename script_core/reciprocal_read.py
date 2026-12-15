"""Paired interventions preserving image counts, times and marginals."""

import hashlib
from collections import Counter
from itertools import combinations, pairwise


def split(times, span):
    a, b = span
    if a >= b or len(times) != 16 or sorted(set(times)) != times:
        raise ValueError("invalid span or readout")
    return [t for t in times if a <= t < b], [t for t in times if not a <= t < b]


def disjoint(x, y):
    return x[1] <= y[0] or y[1] <= x[0]


def crossed(x, y, a, b):
    if not disjoint(a, b):
        return None
    p, r = split(x, a)
    q, s = split(y, b)
    if not p or len(p) != len(q) or split(x, b)[0] or split(y, a)[0]:
        return None
    left = {"OO": x, "PO": sorted(q + r), "OP": sorted(p + s), "PP": y}
    right = {"OO": y, "PO": left["OP"], "OP": left["PO"], "PP": x}
    for k, group in left.items():
        assert Counter(group + right[k]) == Counter(x + y)
        for v, span in ((left, a), (right, b)):
            assert len(split(v[k], span)[0]) == (len(p) if k[0] == "O" else 0)
    return len(p), left, right


def match(bank, readouts, spans):
    import networkx as nx

    graph = nx.Graph()
    edges = {}
    for u, v in combinations(sorted(readouts), 2):
        c = crossed(readouts[u], readouts[v], spans[u], spans[v])
        if c is not None:
            edges[u, v] = c

    def h(edge):
        return hashlib.sha256(
            f"paired1213/{bank}/{edge[0]}/{edge[1]}".encode()
        ).digest()

    for j, (u, v) in enumerate(sorted(edges, key=h)):
        graph.add_edge(u, v, weight=1 << j)
    selected = nx.max_weight_matching(graph, maxcardinality=True)
    return [(u, v, *edges[u, v]) for u, v in sorted(tuple(sorted(e)) for e in selected)]


def coverage(positions, slots, length):
    """Exact hit fraction over the slots-length+1 possible block starts."""
    if (
        not 0 <= length <= slots
        or sorted(set(positions)) != positions
        or not positions
        or positions[0] < 0
        or positions[-1] >= slots
    ):
        raise ValueError("bad block or list")
    if length == 0:
        return 0.0
    cuts = [-1, *positions, slots]
    misses = sum(max(0, b - a - length) for a, b in pairwise(cuts))
    return 1 - misses / (slots - length + 1)
