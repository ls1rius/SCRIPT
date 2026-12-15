"""Compare 152 and 169 full slots within each sealed expanded store."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, reader, read, write, Expanded, COUNT, spread
from script.report_lv_change_pairs import test
from script_core.lv_expand import HEADER


def run(root):
    _, src, dense = sources(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    ref = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    seal = read(root / "sealed.json")
    choices = {}
    cpu = 0
    for k, v in seal["results"].items():
        path = root / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Expanded.restore(path.read_bytes())
        assert obj.images.header[1]
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        start = time.process_time()
        order = sorted(range(COUNT), key=obj.images.ordinal)
        ts = (
            np.array([HEADER.unpack_from(obj.images.slot(j), 4)[0] for j in order])
            / 1000
        )
        sites = [obj.images.ordinal(j) for j in order]
        keys = np.stack(
            [np.frombuffer(obj.images.slot(j)[-768:], np.int8) for j in order]
        ).astype(np.float32)
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        mask = np.flatnonzero(np.isin(sites, spread(obj.header[2], 152)))
        assert len(mask) == 152
        old = mask[np.argsort(-(text @ keys[mask].T), kind="stable")[:, :16]]
        new = np.argsort(-(text @ keys.T), kind="stable")[:, :16]
        cpu += time.process_time() - start
        for u, a, b in zip(ids, old, new, strict=True):
            assert u not in choices
            choices[u] = (k, ts, mask, a, b)
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    rows = []
    for r in read(labels)["rows"]:
        if r["clock"] or not r["interval"]:
            continue
        u = r["uid"]
        k, ts, mask, a, b = choices[u]
        lo, hi = r["interval"]
        hit = (lo <= ts) & (ts < hi)
        assert sorted(ts[a].tolist()) == ref[u]["selected"]["U"]
        assert int(hit[a].any()) == ref[u]["U"]
        assert not (set(b) - set(a)) & set(mask)
        rows.append(
            dict(
                uid=u,
                key=k,
                U=int(hit[a].any()),
                E=int(hit[b].any()),
                old=int(hit[mask].any()),
                stored=int(hit.any()),
                new=len(set(b) - set(a)),
                times=dict(U=ts[a].tolist(), E=ts[b].tolist()),
            )
        )
    assert len(rows) == 1089
    t = test([r["key"] for r in rows], [r["E"] - r["U"] for r in rows])
    totals = {a: sum(r[a] for r in rows) for a in ("U", "E", "old", "stored", "new")}
    print(totals, t)
    write(
        root / "report.json",
        dict(
            seal=reader.sha(root / "sealed.json"),
            totals=totals,
            test=t,
            passed=t["ci"][0] > 0 and t["p"] < 0.05,
            cpu=cpu,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
