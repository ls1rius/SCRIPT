"""Rank the best in-interval frame directly to check all 601 delays."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_tail_trajectory import read, reader, timeline, write


def compare(z, inside):
    # The earliest strongest in-window frame is globally selected iff
    # fewer than 16 earlier-or-higher-scoring competitors precede it.
    winner = np.where(inside, z, -np.inf).argmax(1)
    t = np.arange(192)
    v = np.take_along_axis(z, winner[:, None], axis=1)
    better = (z > v) | ((z == v) & (t < winner[:, None]))
    avail = inside.any(1)
    raw = (better.sum(1) < 16) & avail
    # Four mandatory representatives plus 12 nonrepresentatives.
    best = z[:, 160:].reshape(-1, 4, 8).argmax(2) + np.arange(160, 192, 8)
    mandatory = np.take_along_axis(inside, best, axis=1).any(1)
    residual = better.sum(1) - np.take_along_axis(better, best, axis=1).sum(1)
    return {
        "global": raw,
        "adaptive": mandatory | (avail & (residual < 12)),
        "available": avail,
    }


def check(root):
    meta = read(root / "design.json")
    source = read(ROOT / meta["input"] / "design.json")
    bounds = {r["uid"]: r["interval"] for r in read(ROOT / source["labels"])["rows"]}
    d = read(root / "report.json")
    rows = {r["uid"]: r for r in d["rows"]}
    by = sorted(root.glob("gpu-*"))
    grid = timeline(
        max(c["n"] for part in by for c in read(part / "cases.json").values())
    )
    seen = set()
    life = []
    for part in by:
        for k in read(part / "cases.json"):
            folder = part / "shards/s0"
            name = folder / (k + ".npz")
            assert reader.sha(name) == read(folder / (k + ".json"))["sha"]
            with np.load(name, allow_pickle=False) as f:
                times, scores, uids = f["times"], f["scores"], f["uids"]
            for u, z in zip(uids, scores, strict=True):
                assert u not in seen and rows[u]["key"] == k
                seen.add(u)
                lo, hi = map(int, bounds[u])
                stamps = times[grid[hi - 192 : hi - 192 + 601]] // 1000
                assert np.array_equal(stamps[:, -1], np.arange(hi - 1, hi + 600))
                assert (stamps < np.arange(hi, hi + 601)[:, None]).all()
                hit = compare(z, (stamps >= lo) & (stamps < hi))
                for method, h in hit.items():
                    assert np.packbits(h).tobytes().hex() == rows[u]["hits"][method]
                life.append(int(hit["available"].sum()))
    assert len(seen) == 556
    result = {
        "at": reader.now(),
        "questions": len(seen),
        "per_policy": len(seen) * 601,
        "never_lost": life.count(601),
        "lost_at_32": life.count(32),
        "first_loss_censored_at_601": np.quantile(
            life, [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
    }
    print(result)
    write(root / "checked.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out)
