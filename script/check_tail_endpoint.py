"""Independent additive DP on all 32 possible last annotated slots."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_tail_endpoint import DESIGN, read, reader, write


def solve(z, q, h):
    # A slot last displayed j samples ago hits for exactly W-j of the W widths.
    w = len(z)

    def loss(n):
        return n * (n - 1) // 2

    table = {-h: (0, 0.0, ())}
    for step in range(q):
        nxt = {}
        for i in range(step, w - q + step + 1):
            nxt[i] = min(
                (cost + loss(i - j), s - float(z[i]), prefix + (i,))
                for j, (cost, s, prefix) in table.items()
                if j < i
            )
        table = nxt
    best = min(
        (cost + loss(w - j) - loss(h), s, prefix)
        for j, (cost, s, prefix) in table.items()
    )
    return best[2]


def coverage(days, h):
    a = np.arange(32)
    last = np.maximum.accumulate(np.where(np.isin(a, days), a, -h))
    return np.sum((a - last)[:, None] < np.arange(1, 33), axis=0)


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    d = read(root / "design.json")
    f = ROOT / d["snapshots"] / "choices.jsonl"
    assert reader.sha(f) == d["sha"]
    rows = read(root / "snapshots.json")["rows"]
    count = 0
    with f.open() as source:
        for r, line in zip(rows, source, strict=True):
            x = json.loads(line)
            assert x["uid"] == r["uid"] and r["key"] == x["key"]
            z = x["scores"]
            baseline = sorted(sorted(range(192), key=lambda i: -z[i])[:16])
            hist = [i for i in baseline if i < 160]
            h = (
                min(32, x["times"][160] // 1000 - x["times"][hist[-1]] // 1000)
                if hist
                else 32
            )
            q = 16 - len(hist)
            target = solve(z[160:], q, h)
            ids = r["indices"]
            assert (
                baseline == ids["global"]
                and hist + [i + 160 for i in target] == ids["endpoint"]
            )
            opt = coverage(target, h)
            for a, v in ids.items():
                assert v[: len(hist)] == hist and len(v) == 16 and sorted(set(v)) == v
                c = coverage([i - 160 for i in v if i >= 160], h)
                assert (opt >= c).all()
                if a == "global":
                    count += int((opt > c).any())
    result = {
        "at": reader.now(),
        "n": len(rows),
        "widths": 32,
        "beats_global_some_width": count,
    }
    write(root / "checked.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
