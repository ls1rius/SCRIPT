"""Fixed scale and time ablation on closed VQ appearance histories."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_instance_vq import (
    collect,
    read,
    reader,
    write,
    unit,
    InstanceBank,
    spread,
    SLOTS,
    score,
    inference,
)

DESIGN = "3ee1885710d16855f77d8992795d24bb5a2307348e21ed59e2ba9139b85df639"


def select(state, query):
    x = np.stack([state.at(i)[2][1:] for i in range(state.n)])
    sim = x.astype(float) @ unit(query.astype(float)).T
    std = sim.std(axis=(0, 1))
    T, V, B = sim.transpose(2, 0, 1)
    a, b, c = ((sim - sim.mean(axis=(0, 1))) / np.maximum(std, 1e-9)).transpose(2, 0, 1)
    R = np.arange(state.n)[:, None] / state.n
    vals = dict(
        T=T,
        H=(T + V) / 2,
        Z=(a + b) / 2,
        C=(a + c) / 2,
        TZ=a + R,
        ZR=(a + b) / 2 + R,
        CR=(a + c) / 2 + R,
        latest=R,
    )
    live = set(spread(state.n, SLOTS))
    views = {}
    for name, v in vals.items():
        z = v.max(axis=1)
        top = sorted(range(state.n), key=lambda i: (-z[i], -i))
        views[name] = dict(
            time=top[0],
            region=int(v[top[0]].argmax()) if name != "latest" else None,
            live=[i for i in top if i in live][:8],
        )
    return views, std.tolist()


def run(root):
    assert reader.sha(root / "recency_design.json") == DESIGN
    cases = collect(root)
    prev = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    f = root / "gpu/shards/s0"
    hashes = read(f / "states.json")
    with np.load(f / "queries.npz") as z:
        queries = np.concatenate((z["text"][:, None], z["crops"]), axis=1)
        ids = z["ids"].tolist()
    rows = []
    for u, q in zip(ids, queries, strict=True):
        c = cases[u]
        p = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
        assert reader.sha(p) == hashes[p.name]
        routes, std = select(InstanceBank(p.read_bytes()), q)
        assert all(routes[a] == prev[u]["routes"][a] for a in ["T", "H"])
        rows.append(
            dict(uid=u, video=c["video"], std=std, hits=score(c, routes), routes=routes)
        )
    keys = np.array([r["video"] for r in rows])
    totals = {a: sum(r["hits"][a] for r in rows) for a in rows[0]["hits"]}
    tests = {}
    for a, b in [
        ("ZR", "TZ"),
        ("ZR", "CR"),
        ("Z", "T"),
        ("Z", "H"),
        ("ZR", "Z"),
        ("TZ", "T"),
        ("ZR", "latest"),
        ("ZR_8", "TZ_8"),
    ]:
        delta = np.array([r["hits"][a] - r["hits"][b] for r in rows])
        tests[a + "-" + b] = dict(
            inference(keys, delta), gain=int(sum(delta > 0)), loss=int(sum(delta < 0))
        )
    ratios = [r["std"][1] / r["std"][0] for r in rows]
    stats = np.percentile(ratios, [25, 50, 75]).tolist()
    passed = all(
        tests[a]["p"] < 0.05 and tests[a]["ci"][0] > 0 for a in ["ZR-TZ", "ZR-CR"]
    )
    write(
        root / "recency.json",
        dict(
            complete=True,
            at=reader.now(),
            design=DESIGN,
            passed=passed,
            ratios=stats,
            totals=totals,
            tests=tests,
            rows=rows,
        ),
    )
    print(stats, totals)
    for k, v in tests.items():
        print(k, v["net"], v["p"], v["ci"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
