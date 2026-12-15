"""Independent check of historical hit counts and feasible nearest-slot readout."""

from pathlib import Path
import sys, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_evicted_keys import restore, inference


def evaluate(root, src):
    read = lambda p: json.loads(p.read_text())
    prev = read(root / "report.json")
    old = {r["uid"]: r for r in prev["rows"]}
    labels = {
        r["uid"]: r["interval"]
        for r in read(
            ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
        )["rows"]
    }
    rows = []
    for k, m in prev["metrics"].items():
        bank, time, h = restore((root / "states" / k).read_bytes())
        live = np.array(bank.times())
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as z:
            q = z["text"]
            uids = z["uids"].tolist()
            stamps = z["ts"] / 1000
            # Verification only. Selection below uses closed states and queries.
            assert set(time) == set(stamps) - set(live)
            assert np.array_equal(h > 0, z["keys"][np.searchsorted(stamps, time)] >= 0)
        keys = bank.matrix().astype(np.float32)
        sim = q @ (keys / np.linalg.norm(keys, axis=1, keepdims=True)).T
        hs = q @ h.T
        for i, u in enumerate(uids):
            if u not in old:
                continue
            lo, hi = labels[u]
            hit = lambda seq: int(any(lo <= v < hi for v in seq))
            top = sorted(range(len(live)), key=lambda j: -sim[i, j])[:16]
            ext = sorted(range(len(time)), key=lambda j: -hs[i, j])[:4]
            r = dict(key=k, uid=u, K=hit(live[top]))
            assert r["K"] == old[u]["K"]
            for a, b in [("nearest", 0), ("shift", len(time) // 2)]:
                chosen = top[:12]
                targets = [time[j - b] for j in ext]
                assert (
                    hit(list(live[chosen]) + targets)
                    == old[u]["hybrid" if a == "nearest" else "shift"]
                )
                for t in targets:
                    j = min(
                        (j for j in range(192) if j not in chosen),
                        key=lambda j: abs(live[j] - t),
                    )
                    chosen.append(j)
                assert len(set(chosen)) == 16
                r[a] = hit(live[chosen])
            rows.append(r)
    assert len(rows) == 1089
    out = dict(
        totals={a: sum(r[a] for r in rows) for a in ("K", "nearest", "shift")}, tests={}
    )
    for a in ("K", "shift"):
        delta = np.array([r["nearest"] - r[a] for r in rows])
        out["tests"][a] = dict(
            inference(np.array([r["key"] for r in rows]), delta),
            gain=int(sum(delta > 0)),
            loss=int(sum(delta < 0)),
        )
    out["passed"] = all(v["ci"][0] > 0 and v["p"] < 0.05 for v in out["tests"].values())
    print(out)
    out["rows"] = rows
    (root / "nearest.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
