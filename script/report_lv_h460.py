"""Compare two read masks on one sealed store, with the earlier int8 reader as context."""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_h460 import (
    sources,
    DESIGN,
    Wide,
    COUNT,
    HEADER,
    spread,
    reader,
    read,
    write,
    source,
)
from script.report_lv_keybits import decode, rotate, compare, verify


def run(root):
    hq, bits, rs = sources(root)
    seal = read(root / "sealed.json")
    assert (
        seal["design"] == DESIGN
        and reader.sha(root / "metrics.json") == seal["metrics"]
    )
    refs = {r["uid"]: r for r in read(bits / "report.json")["rows"]}
    _, _, spec, src = source(rs)
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    routes = read(src / "routes.json")
    rows = []
    cost = 0
    for k, v in read(root / "metrics.json").items():
        path = root / "states" / k
        vec = src / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == v["sha"] and reader.sha(vec) == routes[k]["inputs"]
        with np.load(vec) as z:
            ids, q = z["uids"].tolist(), z["text"]
        w = Wide.restore(path.read_bytes())
        assert w.info == (True, v["writes"])
        t = time.process_time()
        slots = sorted(range(COUNT), key=w.ordinal)
        times = np.array([HEADER.unpack_from(w.slot(j), 4)[0] for j in slots]) / 1000
        x = decode(b"".join(w.slot(j)[-384:] for j in slots), "H")
        sims = rotate(q) @ x.T
        ix = np.arange(COUNT)
        old = np.isin([w.ordinal(j) for j in slots], spread(v["n"], 384))
        assert old.sum() == 384
        order = np.argsort(-sims, kind="stable")
        cost += time.process_time() - t
        for i, u in enumerate(ids):
            if u not in refs:
                continue
            lo, hi = labels[u]
            r = refs[u]
            assert r["key"] == k
            rank = order[i]
            sub = rank[old[rank]]
            assert times[sub[:16]].tolist() == r["times"]["H"]
            inside = (lo <= times) & (times < hi)
            choices = dict(H=sub, W=rank)
            hits = {a: int(inside[j[:16]].any()) for a, j in choices.items()}
            assert hits["H"] == r["hits"]["H"]
            hits["D"] = r["hits"]["D"]
            rows.append(
                dict(
                    uid=u,
                    key=k,
                    duration=hi - lo,
                    hits=hits,
                    coverage={a: int(inside[j].any()) for a, j in choices.items()},
                    new=int((~old[rank[:16]]).sum()),
                    times=times[rank[:16]].tolist(),
                )
            )
    assert len(rows) == len(set(r["uid"] for r in rows)) == 1089
    results = {}
    for group, part in [
        ("all", rows),
        ("short", [r for r in rows if r["duration"] <= 8]),
    ]:
        keys = [r["key"] for r in part]
        hits = {a: np.array([r["hits"][a] for r in part]) for a in "HWD"}
        cov = {a: np.array([r["coverage"][a] for r in part]) for a in "HW"}
        tests = {}
        for a in "HD":
            diff = hits["W"] - hits[a]
            tests[a] = compare(keys, diff)
            verify(keys, diff, 1, tests[a])
        results[group] = dict(
            n=len(part),
            hits={a: int(x.sum()) for a, x in hits.items()},
            coverage={a: int(x.sum()) for a, x in cov.items()},
            new_hit=int(((1 - cov["H"]) * hits["W"]).sum()),
            extra=float(np.mean([r["new"] for r in part])),
            tests=tests,
        )
    print(results, cost)
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            sealed=reader.sha(root / "sealed.json"),
            passed=results["all"]["tests"]["H"]["ci"][0] > 0,
            results=results,
            cpu=cost,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
