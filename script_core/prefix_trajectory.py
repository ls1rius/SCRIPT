"""Duration-aware evidence availability in a nested stream of visual candidates."""

import numpy as np


def trace(counts, stamps, scores, bounds, stop):
    lo, hi = bounds
    counts = np.asarray(counts)
    if (
        counts.ndim != 1
        or not len(counts)
        or counts[-1] != stop
        or np.any(np.diff(counts) <= 0)
        or stamps.shape != (len(counts), 192)
        or scores.shape != stamps.shape
        or not np.isfinite(scores).all()
        or np.any(np.diff(stamps, axis=1) <= 0)
        or np.any(stamps[:, -1] >= 1000 * counts)
        or not lo < hi <= counts[0]
    ):
        raise ValueError("bad observations")
    active = (stamps >= lo * 1000) & (stamps < hi * 1000)
    order = np.argsort(-scores, axis=1, kind="stable")
    listed = np.take_along_axis(active, order, axis=1)
    rank = np.where(active.any(1), 1 + listed.argmax(1), 193)
    durations = np.diff(np.append(counts, stop + 1))
    storage = rank <= 192
    if np.any(storage[1:] & ~storage[:-1]):
        raise ValueError("resurrected evidence")
    result = {
        "stored_steps": int(durations @ storage),
        "observations": len(counts),
        "stored_start": int(storage[0]),
        "stored_end": int(storage[-1]),
    }
    for k in (8, 16, 32, 64):
        hit = rank <= k
        changes = np.flatnonzero(hit[1:] != hit[:-1]) + 1
        transitions = counts[changes] - counts[0]
        reason = None
        if hit[0] and len(changes):
            j = changes[0]
            idx = order[j - 1, :k]
            prev = set(stamps[j - 1, idx[active[j - 1, idx]]])
            assert prev
            if prev.intersection(stamps[j]):
                reason = "displaced"
            elif storage[j]:
                reason = "selected_removed"
            else:
                reason = "storage_lost"
        result[str(k)] = {
            "start": int(hit[0]),
            "end": int(hit[-1]),
            "steps": int(durations @ hit),
            "flips": transitions.tolist(),
            "first_loss": reason,
        }
    return result


def aggregate(rows, k):
    if not rows:
        raise ValueError("missing rows")
    data = [r[str(k)] for r in rows]
    start = [d for d in data if d["start"]]
    early_lost = [d for d in start if d["flips"]]
    initial_misses = [d for d in data if not d["start"]]
    return {
        "start": len(start),
        "end": sum(d["end"] for d in data),
        "steps": sum(d["steps"] for d in data),
        "ever_lost": len(early_lost),
        "reentered": sum(len(d["flips"]) >= 2 for d in early_lost),
        "initial_miss_recovered": sum(bool(d["flips"]) for d in initial_misses),
        "transient_only": sum(
            bool(d["flips"]) and not d["end"] for d in initial_misses
        ),
        "hidden": sum(d["start"] == d["end"] and bool(d["flips"]) for d in data),
        "multiple": sum(len(d["flips"]) >= 2 for d in data),
        "always": sum(not d["flips"] for d in start),
        "never": sum(not d["flips"] for d in initial_misses),
        "first_loss": {
            a: sum(d["first_loss"] == a for d in early_lost)
            for a in ("displaced", "selected_removed", "storage_lost")
        },
    }
