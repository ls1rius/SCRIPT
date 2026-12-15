"""Actual dyadic stream indices versus matched random subsets at 129 capacities."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_entry_path import DESIGN as RANDOM
from script.audit_entry_path import lv, nlq, read, reader, spread, video_interval, write
from script_core.nested_memory import rank

DESIGN = "4efc3a76669684fdcfd29dbd478fc2aa3d0a3fb621de65b62ef0790683fef906"


def grid_mask(t, anchors, n, tail):
    slots = spread(n - tail, 192 - tail) + list(range(n - tail, n))
    if len(slots) != 192 or list(t) != slots:
        raise ValueError("arrival ticks disagree")
    perm = sorted(range(192 - tail), key=lambda j: rank(slots[j]))
    mask = np.ones((129, 192), dtype=bool)
    mask[:, perm] = np.arange(192 - tail) < np.arange(64 - tail, 193 - tail)[:, None]
    assert np.array_equal(mask[0], anchors)
    for i, m in enumerate(mask):
        assert (
            np.asarray(t)[m].tolist()
            == spread(n - tail, 64 + i - tail) + slots[192 - tail :]
        )
    return mask


def selection(mask, scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    available = mask[:, order]
    chosen = available & (np.cumsum(available, axis=1) <= 16)
    ids = order[np.where(chosen)[1].reshape(len(mask), 16)]
    assert np.all(np.take_along_axis(mask, ids, 1))
    return ids


def summarize(rows):
    keys = [r["key"] for r in rows]
    out = {"n": len(rows)}

    def stats(d):
        s = video_interval(keys, 100 * d)
        del s["per_video_sum"]
        return s

    for tag in ("own", "other", "paired"):
        a, b = [np.stack([r[tag + p] for r in rows]) for p in ("", "_random")]
        assert np.allclose(a[:, [0, -1]], b[:, [0, -1]])
        curvature = 2 * a[:, 64] - a[:, 0] - a[:, -1]
        diff = a - b
        s = {
            "hits": a.sum(0).tolist(),
            "interior": stats(diff[:, 1:-1].mean(1)),
            "curvature": stats(curvature),
            "curve_change": stats(2 * diff[:, 64]),
        }
        if tag == "own":
            step = np.diff(a, axis=1)
            gain = (step > 0).sum(1)
            loss = (step < 0).sum(1)
            flips = gain + loss
            n = int(flips.sum())
            seen = int(np.sum(a[:, 0] != a[:, -1]))
            assert np.array_equal(gain - loss, a[:, -1] - a[:, 0])
            s.update(
                gain=int(gain.sum()),
                loss=int(loss.sum()),
                endpoint=seen,
                hidden=n - seen,
                hidden_fraction=(n - seen) / n if n else None,
                histogram=np.bincount(flips).tolist(),
                multiple=int((flips >= 2).sum()),
                transient_only=int(
                    ((a[:, 0] == 0) & (a[:, -1] == 0) & (flips >= 2)).sum()
                ),
                lost_regained=int(
                    ((a[:, 0] == 1) & (a[:, -1] == 1) & (flips >= 2)).sum()
                ),
            )
        out[tag] = s
    return out


def replay(tag, stream, src, prior):
    with np.load(src / (tag + ".npz")) as r:
        baseline = {
            u: (k, x[0], y[0])
            for u, k, x, y in zip(
                r["uids"], r["keys"], r["own"], r["other"], strict=True
            )
        }
    rows = []
    for k, us, z, t, anchors, labels in stream:
        if len(us) < 2:
            continue
        if tag == "lv":
            n = prior[k]
            mask = grid_mask(np.floor(t).astype(int), anchors, n, 0)
        else:
            mask = grid_mask(np.rint(t * 3).astype(int), anchors, 540, 8)
        ids = np.stack([selection(mask, scores) for scores in z])
        for i, u in enumerate(us):
            if u not in labels:
                continue
            key, expected, expected_other = baseline.pop(u)
            lo, hi = labels[u]
            good = (t >= lo) & (t < hi)
            hits = good[ids].any(2)
            own = hits[i].astype(float)
            other = (hits.sum(0) - own) / (len(us) - 1)
            rows.append(
                {
                    "uid": u,
                    "key": str(key),
                    "own": own,
                    "other": other,
                    "paired": own - other,
                    "own_random": expected,
                    "other_random": expected_other,
                    "paired_random": expected - expected_other,
                }
            )
    assert not baseline
    return rows


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["random"]
    assert reader.sha(src / "design.json") == RANDOM
    spec = read(ROOT / read(src / "design.json")["prior"] / "design.json")
    hist = ROOT / read(ROOT / spec["source"] / "design.json")["source"]
    sizes = {}
    for d in (hist / "test").glob("batch-*"):
        for k in read(d / "cases.json"):
            sizes[k] = read(d / "states" / k / "metadata.json")["samples"]
    assert len(sizes) == 83
    result = {}
    for tag, fn in [("lv", lv), ("nlq", nlq)]:
        rows = replay(
            tag, fn(ROOT / spec["source" if tag == "lv" else "nlq"]), src, sizes
        )
        result[tag] = summarize(rows)
        np.savez_compressed(
            root / (tag + ".npz"),
            uids=[r["uid"] for r in rows],
            keys=[r["key"] for r in rows],
            own=[r["own"] for r in rows],
            other=[r["other"] for r in rows],
        )
        print(tag, result[tag]["own"]["histogram"], flush=True)
    write(root / "report.json", {"at": reader.now(), "complete": True, "stats": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
