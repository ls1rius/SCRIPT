"""Independently check signed contrasts, losses and score ranks on tiered slots."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_tail_trajectory import compare
from script.report_tail_trajectory import read, reader, spread, video_interval, write


def sites(n):
    # Expand all time scales explicitly. Two transitions occur at 376 and 727.
    a = n - 8
    if a < 368:
        return spread(a, 184) + list(range(a, n))
    b = (a + 1) // 2 - 8
    if b < 352:
        old = [2 * j for j in spread(b, 176)]
    else:
        c = (b + 1) // 2 - 16
        old = [4 * j for j in spread(c, 160)] + list(range(4 * c, 2 * b, 4))
    return old + list(range(2 * b, a, 2)) + list(range(a, n))


def main(out):
    root = ROOT / read(out / "design.json")["source"]
    source = read(ROOT / read(root / "design.json")["input"] / "design.json")
    labels = {r["uid"]: r for r in read(ROOT / source["labels"])["rows"]}
    assert reader.sha(out / "curves.npz") == read(out / "report.json")["sha"]
    with np.load(out / "curves.npz") as f:
        rows = dict(zip(f["uids"], f["tier"], strict=True))
        extra = {}
        for m in ["W8", "W32", "W88"]:
            d = f["tier"][:, 1].astype(float) - f[m][:, 1]
            v = video_interval(f["keys"], d.mean(1) * 100)
            del v["per_video_sum"]
            extra[m] = v
    parts = sorted(root.glob("gpu-*"))
    maximum = max(c["n"] for p in parts for c in read(p / "cases.json").values())
    grid = np.asarray([sites(n) for n in range(192, maximum + 1)])
    for part in parts:
        for k in read(part / "cases.json"):
            path = part / "shards/s0" / (k + ".npz")
            assert reader.sha(path) == read(path.with_suffix(".json"))["sha"]
            with np.load(path) as f:
                x, q, u = f["keys"].astype(float), f["queries"], f["uids"]
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            for uid, query in zip(u, q, strict=True):
                lo, hi = map(int, labels[uid]["interval"])
                slots = grid[hi - 192 : hi - 192 + 601]
                hit = compare((x @ query)[slots], (slots >= lo) & (slots < hi))
                assert np.array_equal(rows.pop(uid), [hit["available"], hit["global"]])
    assert not rows
    write(
        out / "checked.json",
        {"at": reader.now(), "comparisons": extra, "verified": 556 * 601},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
