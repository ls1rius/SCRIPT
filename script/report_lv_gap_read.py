"""Diversification by contiguous journal version on sealed LVBench stores."""

import sys, time
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_gap import inputs, read, write, reader, AsOf as Gap, ROOM, LIVE, SIZE
from script_core.lv_asof import AsOf
from script.report_lv_diverse import choose
from script.report_lv_gap import compare
from script.audit_lv_answers import verify

ARMS = "AG AW AT FG FT NG NT".split()
DESIGN = "6ea510dd19dcd7e26db244e553f74ec86080609ef6b77b23a587f221f0199db2"


def select(s, text, cost):
    t = time.process_time()
    ids = s.sites()
    perm = ids.argsort()
    x = np.stack(
        [np.frombuffer(s.slot(i)[4:], np.int8, offset=ROOM) for i in perm]
    ).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    order = np.argsort(-(text @ x.T), kind="stable")
    cost["D"] += time.process_time() - t
    t = time.process_time()
    groups = np.searchsorted(s.runs(), ids[perm], side="right")
    shift = np.roll(groups, LIVE // 2)
    cost["groups"] += time.process_time() - t
    t = time.process_time()
    sim = x @ x.T
    cost["sim"] += time.process_time() - t
    ts = s.records()["ms"][ids[perm]] / 1000
    out = []
    for rank in order.tolist():
        row = {"D": rank[:16]}
        for name, g in [("U", groups), ("X", shift), ("V", None)]:
            t = time.process_time()
            idx = choose(rank, g, sim)
            cost[name] += time.process_time() - t
            assert idx[:8] == rank[:8] and len(idx) == len(set(idx)) == 16
            if g is not None:
                # Independent check via first rank of each version.
                first = {}
                for j in rank:
                    first.setdefault(g[j], j)
                want = list(dict.fromkeys(rank[:8] + list(first.values()) + rank))[:16]
                assert idx == want
            row[name] = idx
        out.append({name: ts[idx].tolist() for name, idx in row.items()})
    return out


def main(root):
    assert reader.sha(root / "design.json") == DESIGN
    design = read(root / "design.json")
    src = ROOT / design["source"]
    assert reader.sha(src / "report.json") == design["sha"]
    ref = read(src / "report.json")
    prior = ROOT / read(src / "design.json")["prior"]
    _, dense, _ = inputs(src)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    meta = {p: read(p / "metrics.json") for p in [src, prior]}
    jobs = {}
    cost = Counter()
    for c in ref["checks"]:
        k = c["key"]
        path = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == routes[k]["inputs"]
        with np.load(path) as z:
            text, ids = z["text"], z["uids"].tolist()
        assert ids == c["ids"]
        for a in ARMS:
            p, cls = (src, Gap) if a.endswith("G") else (prior, AsOf)
            f = p / "states" / (k + "." + a)
            assert reader.sha(f) == meta[p][k]["sha"][a]
            state = cls.restore(f.read_bytes())
            for uid, v in zip(ids, select(state, text, cost), strict=True):
                jobs[uid, a] = v
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    rows = []
    for r in ref["rows"]:
        uid = r["uid"]
        lo, hi = labels[uid]
        row = dict(uid=uid, key=r["key"], times={})
        for a in ARMS:
            v = jobs[uid, a]
            assert v["D"] == r["times"][a]
            for b, t in v.items():
                row["times"][a + b] = t
                row[a + b] = int(any(lo <= j < hi for j in t))
                assert row[a + b] <= r[a + "_stored"]
        rows.append(row)
    assert len(rows) == 1089
    keys = [r["key"] for r in rows]
    totals = {a: sum(r[a] for r in rows) for a in rows[0]["times"]}
    tests = {}
    pairs = [(a + b, a + c) for a in ARMS for b, c in ["UD", "UX", "VD", "UV"]]
    pairs.extend(
        (a + d, b + d) for a, b in [("FG", "AG"), ("AG", "AW")] for d in "DUXV"
    )
    for a, b in pairs:
        diff = np.array([r[a] - r[b] for r in rows])
        test = compare(keys, diff)
        verify(keys, diff, 1, test)
        tests[a + b] = test
    passed = all(
        tests[k]["ci"][0] > 0 and tests[k]["p"] < 0.05 for k in ("AGUAGD", "AGUAGX")
    )
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            complete=True,
            passed=passed,
            stats=totals,
            tests=tests,
            cpu=cost,
            bytes=SIZE,
            rows=rows,
        ),
    )
    print(passed, totals, cost)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
