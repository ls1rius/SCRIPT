"""Check position displacement and recompute paired contrasts from raw letter logits."""

import sys
from pathlib import Path
import itertools
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_interval_swap import read, sha, write, effect


def moved(x, y):
    common = set(x) & set(y)
    slots = [[j for j, t in enumerate(seq) if t not in common] for seq in (x, y)]
    n = sum(x.index(t) != y.index(t) for t in common)
    assert (not n) == (slots[0] == slots[1])
    return n, slots


def position(c):
    h, m, d, r = [c["views"][a] for a in "HMDR"]
    a, x = moved(h, d)
    b, y = moved(r, m)
    assert set(h) - set(d) == set(r) - set(m)
    assert set(d) - set(h) == set(m) - set(r)
    assert all(len(t) == c["n"] for t in x + y)
    assert (h == r) == (d == m)
    return dict(
        H=a,
        M=b,
        slots=x + y,
        identical=h == r,
        one=c["n"] == 1,
        stable=a + b == 0,
        aligned=all(t == x[0] for t in x + y),
    )


def run(root, mode):
    cfg = root / "position_design.json"
    f = root / "7b/candidates.json"
    assert sha(f) == read(cfg)["candidates"]
    cand = read(f)
    meta = {u: position(c) for u, c in cand.items()}
    filters = dict(
        all=lambda v: True,
        stable=lambda v: v["stable"],
        moved=lambda v: not v["stable"],
        single_stable=lambda v: v["stable"] and v["one"],
        single_aligned=lambda v: v["aligned"] and v["one"],
        same_context=lambda v: v["identical"],
        different_context=lambda v: not v["identical"],
    )
    groups = {k: [u for u, v in meta.items() if fn(v)] for k, fn in filters.items()}
    hist = {k: dict(Counter(v[k] for v in meta.values())) for k in ("H", "M")}
    path = root / "positions.json"
    if mode == "prepare":
        assert not path.exists() and not (root / "report.json").exists()
        write(path, dict(sha=sha(cfg), groups=groups, rows=meta, hist=hist))
        print({k: len(g) for k, g in groups.items()}, hist)
        return
    assert mode == "verify"
    frozen = read(path)
    assert (
        frozen["sha"] == sha(cfg)
        and frozen["groups"] == groups
        and frozen["rows"] == meta
    )
    report = read(root / "report.json")
    assert report["complete"]
    truth = ROOT / "workdirs/online-equal-scale-20261213-r1/7b_report.json"
    assert (
        sha(truth) == "f1eb80fee7ddbda5182d3ab600b576c3c0b8828f68ad6abd3268838582ef14c9"
    )
    gold = {v["uid"]: v["gold"] for v in read(truth)["rows"]}
    rows = {r["uid"]: r for r in report["rows"]}
    assert rows.keys() == cand.keys()
    orders = np.array(list(itertools.permutations(range(4))))
    by = {}
    for u, c in cand.items():
        scores = {}
        for name, (s, b) in c["aliases"].items():
            d = root / "7b" if s == "new" else ROOT / s
            assert read(d / "control/queue_status.json")["state"] == "complete"
            r = read(d / "shards/s0" / (u + ".json"))[b]
            assert r["presentation"] == c["views"][name]
            x = np.array(r["original"])
            pred = orders[np.arange(24), x[orders].argmax(1)]
            z = (pred == gold[u]).astype(int)
            assert int(z.sum()) == rows[u]["scores"][name]
            w = np.where(x == x.max(), r["projected"], -np.inf)
            scores[name] = np.r_[z, int(w.argmax() == gold[u])]
        by[u] = scores["H"] - scores["D"] + scores["R"] - scores["M"]
    out = {}
    for name, ids in groups.items():
        if not ids:
            continue
        totals = np.stack([by[u] for u in ids]).sum(0) / 2
        if len({rows[u]["key"] for u in ids}) < 2:
            continue
        t = effect([rows[u] for u in ids])["target"]
        assert np.isclose(totals[:24].mean(), t["net"])
        out[name] = dict(
            test=t,
            first=float(totals[0]),
            projected=float(totals[-1]),
            priority_range=[float(totals[:24].min()), float(totals[:24].max())],
        )
    assert out["all"]["test"] == report["stats"]["all"]["target"]
    write(
        root / "position_results.json",
        dict(positions=sha(path), report=sha(root / "report.json"), groups=out),
    )
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
