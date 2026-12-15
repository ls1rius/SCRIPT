"""Independent rank and prefix checks using only frozen query vectors and sealed stores."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mixed import (
    inputs,
    read,
    write,
    reader,
    Mixed,
    HEADER,
    spread,
    COUNT,
    FULL,
)


def run(root):
    _, dense, _, qa = inputs(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    old = read(root / "report.json")
    assert old["sha"] == reader.sha(root / "assignments.json")
    jobs = read(root / "assignments.json")
    metric = read(root / "metrics.json")
    assert reader.sha(root / "metrics.json") == read(root / "sealed.json")["sha"]
    grid = set()
    large = set()
    counts = {}
    w = s = d = 0
    for n in range(1, max(row["n"] for row in metric.values()) + 1):
        new = set(spread(n, COUNT))
        big = set(spread(n, FULL))
        assert big <= new and big - large <= {n - 1} and new - grid <= {n - 1}
        small = (new - big) - (grid - large)
        assert small <= large | {n - 1}
        w += len(big - large)
        s += len(small)
        d += len(small & large)
        counts[n] = (w, s, d)
        grid, large = new, big
    checked = set()
    for k, m in metric.items():
        p = root / "states" / k
        assert reader.sha(p) == m["sha"]
        obj = Mixed.restore(p.read_bytes())
        assert obj.info == (True, *counts[m["n"]])
        slots = [obj.slot(i) for i in range(COUNT)]
        ms = [HEADER.unpack_from(b, 4)[0] for b in slots]
        assert len(set(ms)) == COUNT
        mat = np.stack([np.frombuffer(b[-768:], np.int8) for b in slots]).astype(float)
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"].astype(float)
        scores = (text @ mat.T) / np.linalg.norm(mat, axis=1)
        for uid, row in zip(ids, scores, strict=True):
            if uid not in jobs:
                continue
            assert uid not in checked and jobs[uid]["key"] == k
            checked.add(uid)
            rank = sorted(range(COUNT), key=lambda j: (-row[j], ms[j]))
            full = [j for j in rank if j < FULL]
            small = [j for j in rank if j >= FULL]
            choices = dict(
                A=rank[:16],
                U=full[:16],
                C=[j for j in rank if j < FULL or j in small[:2]][:16],
            )
            chosen = full[:14]
            while len(chosen) < 16:
                live = [j for j in chosen if j < FULL]
                chosen.append(
                    next(
                        j
                        for j in rank
                        if j not in chosen
                        and (j < FULL or min(abs(ms[j] - ms[i]) for i in live) > 8000)
                    )
                )
            choices["N"] = chosen
            for a, seq in choices.items():
                assert sorted(ms[i] / 1000 for i in seq) == sorted(
                    jobs[uid]["times"][a]
                ), (uid, a)
    assert checked == jobs.keys()
    write(
        root / "audit.json",
        dict(
            sha=reader.sha(root / "report.json"),
            prefixes=len(counts),
            queries=len(checked),
            assignments=4 * len(checked),
        ),
    )
    print(len(counts), len(checked))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
