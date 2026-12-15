"""Reproduce 3 Hz readouts with scalar nearest lookup and independent exact flips."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_evicted_nlq import inputs, read, write, reader
from script.run_evicted_keys import restore
from script.check_recent_replica import exact
from collections import Counter


def run(root):
    src, cases, items, _ = inputs(root)
    result = read(root / "report.json")
    rows = {r["uid"]: r for r in result["rows"]}
    expected = read(root / "routes.json")
    bounds = {v["id"]: (v["lo"], v["hi"]) for v in items}
    count = 0
    for k, c in cases.items():
        p = root / "states" / k
        assert (
            len(p.read_bytes()) == 1048516
            and reader.sha(p) == result["metrics"][k]["state"]
        )
        bank, hist, h = restore(p.read_bytes())
        t = bank.times()
        x = bank.matrix().astype(np.float32)
        z = root / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(z) == result["metrics"][k]["cache"]
        with np.load(z) as a:
            text = a["text"]
            uids = a["uids"].tolist()
        sim = text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T
        sim2 = text @ h.T
        for i, u in enumerate(uids):
            order = sorted(range(192), key=lambda j: -sim[i, j])
            extra = sorted(range(len(h)), key=lambda j: -sim2[i, j])[:4]
            base = [t[j] for j in order[:12]]
            views = {
                "K": [t[j] for j in order[:16]],
                "M": base + [hist[j] for j in extra],
            }
            for a, seq in [
                ("A", views["K"][:4]),
                ("N", [hist[j] for j in extra]),
                ("S", [hist[j - len(h) // 2] for j in extra]),
            ]:
                chosen = base.copy()
                for target in seq:
                    chosen.append(
                        min(
                            (v for v in t if v not in chosen),
                            key=lambda v: abs(v - target),
                        )
                    )
                views[a] = chosen
            lo, hi = bounds[u]
            for a, v in views.items():
                assert sorted(v) == expected[u][a]
                assert rows[u][a] == int(any(lo <= float(tick) / 3 < hi for tick in v))
                count += 1
    assert count == 2220
    for a in "KSA":
        delta = Counter()
        for r in rows.values():
            delta[r["video"]] += r["N"] - r[a]
        assert (
            len(delta) == 60
            and exact(list(delta.values())) == result["stats"]["tests"][a]["p"]
        )
    write(
        root / "checked.json",
        dict(at=reader.now(), complete=True, views=count, exact_tests=3),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
