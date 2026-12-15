"""Independent numerical and slot-order checks for quota curves."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_bin_quota import read, reader, write
from script_core.tail_trajectory import policies


def verify(root):
    path = root / "choices.jsonl"
    assert (
        reader.sha(path)
        == "25acab0c62adea9852a0532f559ce7239ffd29c7c58fe31f6828868e9c9b4389"
    )
    spec = read(root / "design.json")
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(ROOT / spec["banks"] / "design.json")["labels"])[
            "rows"
        ]
    }
    rows = read(root / "report.json")["rows"]
    with path.open() as f:
        sel = [json.loads(line) for line in f]
    scores = np.array([s["scores"] for s in sel])
    methods = policies(scores)
    subsets = {
        "stratified": ("stratified", 4),
        "center": ("center", 4),
        "history": ("top", 0),
        "recent": ("top", 16),
    }
    for m, v in methods.items():
        if m in subsets:
            a, b = subsets[m]
            assert [s["curves"][a][b] for s in sel] == v.tolist()
        else:
            assert [s["methods"][m] for s in sel] == v.tolist()
    grid = np.arange(32)
    checks = 0
    for row, s in zip(rows, sel, strict=True):
        assert row["uid"] == s["uid"] and row["stop"] == s["stop"]
        lo, hi = labels[row["uid"]]
        times = np.asarray(s["times"])
        inside = (lo * 1000 <= times) & (times < hi * 1000)
        z = s["scores"]
        for m, indices in s["methods"].items():
            assert row["ok"][m] == int(inside[indices].any())
        for q in range(17):
            assignment = ((grid + 1) * q - 1) // 32
            groups = [160 + np.flatnonzero(assignment == i) for i in range(q)]
            buckets = np.array([160 + 32 * i // q for i in range(q)]) if q else []
            assert [int(g[0]) for g in groups] == list(buckets)
            for m, curve in s["curves"].items():
                ix = curve[q]
                assert int(inside[ix].any()) == row["curves"][m][q]
                if m != "adaptive":
                    assert sum(i >= 160 for i in ix) == q
                if m in ("center", "stratified", "adaptive"):
                    assert all(set(ix).intersection(g) for g in groups)
                checks += 1
            hist = s["curves"]["top"][q][: 16 - q]
            phit = (
                1.0
                if inside[hist].any()
                else 1.0 - np.prod([np.mean(~inside[g]) for g in groups])
            )
            assert abs(phit - row["curves"]["random"][q]) < 1e-12
            # Starting at unconstrained top16, missing groups can be filled
            # by dropping the lowest-score redundant members.
            current = set(s["methods"]["global"])
            required = {int(g[np.argmax(np.take(z, g))]) for g in groups}
            pool = current - required
            drop = sorted(pool, key=lambda i: (z[i], -i))[: len(required - current)]
            assert (
                sorted((current | required) - set(drop)) == s["curves"]["adaptive"][q]
            )
    result = {
        "n": len(rows),
        "methods": list(methods),
        "selection_checks": checks,
        "expectations": len(rows) * 17,
        "at": reader.now(),
    }
    write(root / "checked.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args().out)
