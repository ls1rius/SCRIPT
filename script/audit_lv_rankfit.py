"""Verify held-out allocations, optimum on train-only labels, and selected timestamps."""

import sys, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader


def run(d):
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    intervals = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]
        if r["interval"] and not r["clock"]
    }
    report = read(d / "report.json")
    rows = {r["uid"]: r for r in report["rows"]}
    assert rows.keys() == intervals.keys()
    manifest = read(d / "manifest.json")["records"]
    models = read(d / "models.json")
    videos = sorted(
        manifest, key=lambda k: hashlib.sha256(b"rankfit1/" + k.encode()).hexdigest()
    )
    assert len(videos) == 83
    data = []
    for i, k in enumerate(videos):
        assert manifest[k]["fold"] == i % 5
        p = d / "features" / (k + ".npz")
        assert reader.sha(p) == manifest[k]["sha"]
        with np.load(p) as z:
            ids, ts, v, s, order = (z[a] for a in ("uids", "ts", "v", "s", "order"))
            for j, u in enumerate(ids.tolist()):
                if u not in rows:
                    continue
                assert rows[u]["key"] == k
                lo, hi = intervals[u]
                target = np.array([lo <= t < hi for t in ts])
                data.append((u, i % 5, v[j], s[j], order[j], target))
    fold = np.array([r[1] for r in data])
    v, s, e, y = [np.stack([r[j] for r in data]) for j in range(2, 6)]
    assert len(data) == len(rows) == 1089 and len(set(r[0] for r in data)) == 1089
    worst = 0
    totals = {}
    for a in "EVSX":
        x = (
            v
            if a in "EV"
            else np.dstack((v, s if a == "S" else s[:, (np.arange(169) - 84) % 169, :]))
        )
        scores = np.empty(y.shape)
        for i in range(5):
            if a == "E":
                scores[fold == i] = -np.argsort(e[fold == i], axis=1)
                continue
            m = models[a][i]
            w = np.array(m["weights"])
            train = (fold != i) & y.any(1)
            assert m["fold"] == i and train.sum() == m["train"]
            z = x[train]
            p = z @ w
            p = np.exp(p - p.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            residual = p - y[train] / y[train].sum(1, keepdims=True)
            rms = np.sqrt(z.var(1).mean(0)).clip(1e-8)
            grad = np.einsum("ijk,ij->k", z, residual) / len(z) / rms + 0.01 * rms * w
            worst = max(worst, float(np.abs(grad).max()))
            scores[fold == i] = x[fold == i] @ w
        total = 0
        for j, (u, _, _, _, base, mask) in enumerate(data):
            seq = sorted(base.tolist(), key=lambda b: -scores[j, b])
            rank = next((n + 1 for n, b in enumerate(seq) if mask[b]), 170)
            assert rows[u][a] == dict(rank=rank, top=seq[:16])
            total += int(rank <= 16)
        assert total == report["stats"][a]["16"]
        totals[a] = total
    assert worst < 1e-5
    print(worst, totals)
    write(d / "audit.json", dict(max_gradient=worst, totals=totals))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
