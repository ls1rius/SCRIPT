"""Query-dependent readout over nested dyadic time grids. No labels or intervals."""

import hashlib

import numpy as np

from script_core.online_retention import spread

BUDGETS = (16, 64, 192)


def subgrids(n):
    if n < 192:
        raise ValueError("shorter than the fixed cache")
    reference = spread(n, 192)
    order = {index: j for j, index in enumerate(reference)}
    return {f"k{k}": [order[i] for i in spread(n, k)] for k in BUDGETS}


def rotate(key, uids):
    if len(uids) < 2 or len(set(uids)) != len(uids):
        raise ValueError("need distinct question IDs")
    order = sorted(
        uids,
        key=lambda uid: hashlib.sha256(f"lv-rotate-v1/{key}/{uid}".encode()).digest(),
    )
    return dict(zip(order, order[1:] + order[:1]))


def top16(times, scores, positions):
    if len(times) != len(scores) or len(positions) < 16:
        raise ValueError("selection dimensions")
    # Only the retained scores affect selection. The archived matrix is read-only replay input.
    best = sorted(positions, key=lambda j: (-scores[j], j))[:16]
    return [times[j] for j in sorted(best)]


def select(key, n, times, archive, extra=None):
    if len(times) != 192 or times != sorted(set(times)):
        raise ValueError("invalid times")
    uids = archive["uids"]
    if (
        np.shape(archive["scores"]) != (len(uids), 192)
        or not np.isfinite(archive["scores"]).all()
    ):
        raise ValueError("bad score array")
    ids = rotate(key, uids)
    pools = subgrids(n)
    selections = {}
    if extra is not None:
        more = extra["times"]
        if (
            not set(times) <= set(more)
            or sorted(set(more)) != more
            or extra["uids"] != uids
            or np.shape(extra["scores"]) != (len(uids), len(more))
            or not np.isfinite(extra["scores"]).all()
        ):
            raise ValueError("nested archive mismatch")
    for i, uid in enumerate(uids):
        row = archive["scores"][i]
        arms = {name: top16(times, row, idx) for name, idx in pools.items()}
        if extra is not None:
            arms["nested_top"] = top16(more, extra["scores"][i], range(len(more)))
        selections[uid] = arms
    for uid, other in ids.items():
        selections[uid]["rotated"] = selections[other]["k192"].copy()
        selections[uid]["text"] = []
    return selections, ids
