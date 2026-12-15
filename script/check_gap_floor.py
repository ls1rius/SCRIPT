"""Check every greedy step via union lengths at the original gap breakpoints."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_gap_floor import inputs, read, reader, streams, write


def lengths(v, steps, span):
    # Number of unit intervals in the union of [t-d,t] clipped to [0,T-d].
    # This also gives the continuous length as all endpoints are integer ticks.
    t = np.asarray(v, dtype=np.int64)[..., None, :]
    w = steps[:, None]
    prev = np.concatenate((np.zeros_like(t[..., :1]), t[..., :-1]), axis=-1)
    left = np.maximum(t - w, prev)
    right = np.minimum(t, span - w)
    return (right - left).clip(min=0).sum(axis=-1)


def independent(t, span, z, first):
    start = t[np.sort(first)]
    steps = np.unique(np.diff(np.r_[0, start, span]))
    reference = lengths(start, steps, span)
    # Between original gap lengths, original hit length is affine and
    # candidate hit length is concave, so minima occur at the endpoints.
    current = np.sort(first)
    count = 0
    checked = 0
    while True:
        outside = np.setdiff1d(np.arange(len(t)), current, assume_unique=True)
        r, c = np.where(z[current, None] < z[outside][None, :])
        if not len(r):
            break
        drop, add = current[r], outside[c]
        by_gain = np.lexsort((drop, add, z[drop] - z[add]))
        for offset in range(0, len(r), 16):
            block = by_gain[offset : offset + 16]
            candidates = np.tile(current, (len(block), 1))
            candidates[np.arange(len(block)), r[block]] = add[block]
            candidates.sort(axis=1)
            checked += len(block)
            valid = np.flatnonzero(
                (lengths(t[candidates], steps, span) >= reference).all(axis=1)
            )
            if len(valid):
                current = candidates[valid[0]]
                count += 1
                break
        else:
            break
    return current, count, checked


def check(root):
    _, _, spec = inputs(root)
    sha = reader.sha(root / "choices.json")
    assert sha == read(root / "selection.json")["hash"]
    rec = read(root / "choices.json")
    result = {}
    for tag in ("lv", "nlq"):
        counters = {"queries": 0, "swaps": 0, "legal_checks": 0, "changed": 0}
        for key, ids, t, base, span, scores, _ in streams(spec, tag):
            saved = rec[tag][key]
            assert t.tolist() == saved["ticks"] and span == saved["span"]
            grid = set(base.tolist())
            for u, z in zip(ids, scores, strict=True):
                order = sorted(range(len(t)), key=lambda i: (-z[i], i))
                first = sorted([i for i in order if t[i] in grid][:16])
                out, n, checks = independent(t, span, z, first)
                r = saved["queries"][u]
                assert (
                    first == r["pos"]["k64"]
                    and n == r["steps"]
                    and out.tolist() == r["pos"]["floor"]
                )
                changes = len(set(out) - set(first))
                assert changes == r["changed"]
                eq = sorted(
                    [i for i in order if i in first][: 16 - changes]
                    + [i for i in order if i not in first][:changes]
                )
                assert r["pos"]["equal"] == eq
                assert r["pos"]["k192"] == sorted(order[:16])
                counters["queries"] += 1
                counters["swaps"] += n
                counters["legal_checks"] += checks
                counters["changed"] += changes
        assert counters["queries"] == {"lv": 1274, "nlq": 429}[tag]
        result[tag] = counters
        print(tag, counters, flush=True)
    write(
        root / "checked.json",
        {"selection": sha, "complete": True, "at": reader.now(), **result},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out.resolve())
