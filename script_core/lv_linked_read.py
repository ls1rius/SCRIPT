"""Query-time reverse lookup of confirmed versions by surviving image ID."""

import numpy as np
from script_core.lv_journal import CUTS, COUNT, ROOM, HEADER, unit


def links(data, sites):
    """Return raw label IDs (zero = absent) for the two provenance policies."""
    n = len(data)
    if n < 2 or not np.all(np.diff(sites) > 0) or sites[0] < 0 or sites[-1] >= n:
        raise ValueError("invalid evidence ordinals")
    live = np.full(n, -1, dtype=np.int32)
    live[sites] = np.arange(len(sites))
    out = {a: np.zeros((len(sites), 5), np.uint8) for a in "LM"}
    for j in range(5):
        raw = data["raw"][:, j]
        v = data["state"][:, j]
        version = np.cumsum(np.r_[True, (v[1:] != v[:-1]) | (data["reset"][1:] != 0)])
        pair = (
            np.flatnonzero(
                (v[1:] != 0)
                & (v[1:] == raw[1:])
                & (raw[1:] == raw[:-1])
                & (data["reset"][1:] == 0)
            )
            + 1
        )
        if not len(pair):
            continue
        ids = version[pair]
        # Within each version, later observations have larger live indices.
        latest = np.full(version[-1] + 1, -1, dtype=int)
        np.maximum.at(latest, ids, pair)
        end = latest[latest >= 0]
        recent = np.maximum(live[end], live[end - 1])
        any_live = np.full_like(latest, -1)
        np.maximum.at(any_live, ids, np.maximum(live[pair], live[pair - 1]))
        for a, index in [("L", any_live[latest >= 0]), ("M", recent)]:
            ok = index >= 0
            positions = index[ok]
            if len(np.unique(positions)) != len(positions):
                raise ValueError("overlapping versions")
            out[a][positions, j] = v[end[ok]]
    assert np.all((out["M"] == 0) | (out["M"] == out["L"]))
    return out


def select(base, linked_scores, eligible, policy):
    if policy not in ("L", "M", "X", "G"):
        raise ValueError("policy")
    pool = np.array(eligible, dtype=bool)
    pool[base[:12]] = False
    ids = np.flatnonzero(pool)
    if policy == "G":
        rank = base[pool[base]]
    else:
        values = linked_scores[ids]
        if policy == "X":
            values = np.roll(values, len(ids) // 2)
        rank = ids[np.argsort(-values, kind="stable")]
    chosen = list(base[:12]) + list(rank[:4])
    count = len(chosen) - 12
    if count < 4:
        fill = [i for i in base if i not in chosen]
        chosen += fill[: 4 - count]
    if len(set(chosen)) != 16:
        raise ValueError("read budget")
    return np.array(chosen), count


def inputs(state):
    if not state.images.header[1]:
        raise ValueError("unsealed")
    slots = sorted((state.images.info(j)[0], j) for j in range(COUNT))
    records = state.records()
    offset = state.header[2] - len(records)
    sites = np.array([i for i, j in slots]) - offset
    labels = links(records, sites)
    stamps = np.array(
        [HEADER.unpack_from(state.images.payload(j))[0] for i, j in slots]
    )
    assert np.array_equal(stamps, records["ms"][sites])
    features = np.stack(
        [np.frombuffer(state.images.payload(j), np.int8, offset=ROOM) for i, j in slots]
    )
    return stamps, unit(features), labels


def rank(state, text):
    stamps, images, labels = inputs(state)
    base = np.argsort(-(text @ images.T), kind="stable")
    sim = text.astype(float) @ state.matrix().astype(float).T
    score = {a: np.zeros((len(text), COUNT)) for a in labels}
    for j, (lo, hi) in enumerate(zip(CUTS, CUTS[1:])):
        c = sim[:, lo:hi] - sim[:, lo + 1 : hi].mean(axis=1, keepdims=True)
        c[:, 0] = 0.0
        for a in labels:
            score[a] += c[:, labels[a][:, j]]
    eligible = {a: np.any(y != 0, axis=1) for a, y in labels.items()}
    choices = []
    for i, b in enumerate(base):
        row = {"U": (b[:16], 0)}
        for a in "LMXG":
            key = "M" if a == "M" else "L"
            row[a] = select(b, score[key][i], eligible[key], a)
        choices.append(row)
    return choices, stamps, eligible
