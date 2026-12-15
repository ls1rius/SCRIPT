"""Test whether simple local or dispersed additions explain the history gain."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_evicted_qa import read, reader, restore, write
from script.report_mid_ties import inference

DESIGN = "0359f366ee0b77a8a61275628d7d33b4b8fd5f0cc7d50f4db7f096155cc1ce92"


def extend(t, base, targets=None):
    chosen = list(base)
    for j in range(4):
        if targets is None:
            distance = np.abs(t[:, None] - t[chosen]).min(axis=1)
            pos = np.argmax(distance)
        else:
            distance = np.abs(t - targets[j])
            distance[chosen] = np.inf
            pos = np.argmin(distance)
        chosen.append(int(pos))
    return chosen


def rank(sim):
    return np.argsort(-sim, kind="stable")


def select(bank, time, h, text, uids, queries):
    t = np.array(bank.times())
    x = bank.matrix().astype(np.float32)
    raw = rank(text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T)
    sign = rank(text @ np.where(x >= 0, 1.0, -1.0).T)
    past = rank(text @ h.T)[:, :4]
    ids = sorted(u for u in queries if u != "anchor")
    assert len(ids) > 1
    for j, u in enumerate(ids):
        i = uids.index(u)
        donor = uids.index(ids[(j + 1) % len(ids)])
        base = raw[i, :12].tolist()
        choices = dict(K=raw[i, :16], D=extend(t, base))
        for name, targets in dict(
            A=t[raw[i, :4]],
            B=t[sign[i, :4]],
            C=t[[v for v in sign[i] if v not in base][:4]],
            N=time[past[i]],
            S=np.roll(time, len(time) // 2)[past[i]],
            F=time[past[donor]],
        ).items():
            choices[name] = extend(t, base, targets)
        views = {a: sorted(t[v].tolist()) for a, v in choices.items()}
        assert all(len(set(v)) == 16 for v in views.values())
        assert {a: views[a] for a in "KNS"} == queries[u]["views"]
        yield u, views


def compare(rows):
    keys = np.array([r["key"] for r in rows])
    first = np.array([r["N"] for r in rows])
    out = dict(n=len(rows), hits={}, tests={})
    for a in "KNASBCDF":
        y = np.array([r[a] for r in rows])
        out["hits"][a] = int(y.sum())
        if a != "N":
            z = first - y
            out["tests"][a] = dict(
                inference(keys, z), gain=int(sum(z > 0)), loss=int(sum(z < 0))
            )
    out["shared_gain"] = sum(r["N"] and not r["K"] and r["A"] for r in rows)
    return out


def main(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    qa = ROOT / cfg["qa"]
    spec = read(qa / "design.json")
    hist = ROOT / spec["history"]
    queries = read(qa / "7b/queries.json")
    routes = {}
    for k, m in read(hist / "report.json")["metrics"].items():
        name = "index_" + k
        if name not in queries:
            continue
        state = hist / "states" / k
        assert reader.sha(state) == m["sha"]
        bank, time, h = restore(state.read_bytes())
        with np.load(ROOT / spec["cache"] / "gpu/shards/s0" / (k + ".npz")) as z:
            for u, v in select(
                bank, time, h, z["text"], z["uids"].tolist(), queries[name]
            ):
                assert u not in routes
                routes[u] = (k, v)
    assert len(routes) == 1096
    write(root / "routes.json", routes)
    old = {r["uid"]: r for r in read(hist / "nearest.json")["rows"]}
    labels = ROOT / cfg["labels"]
    rows = []
    for r in read(labels)["rows"]:
        if r["clock"] or not r["interval"]:
            continue
        u = r["uid"]
        k, views = routes[u]
        assert k == r["key"]
        lo, hi = r["interval"]
        hits = {a: int(any(lo <= v < hi for v in seq)) for a, seq in views.items()}
        assert all(
            hits[a] == old[u][b] for a, b in zip("KNS", ["K", "nearest", "shift"])
        )
        rows.append(dict(key=k, uid=u, length=hi - lo, **hits))
    assert len(rows) == len(old) == 1089
    stats = compare(rows)
    p = stats["tests"]["A"]
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=p["ci"][0] > 0 and p["p"] < 0.05,
            at=reader.now(),
            design=DESIGN,
            code=reader.sha(Path(__file__)),
            labels=reader.sha(labels),
            stats=stats,
            short=compare([r for r in rows if r["length"] <= 10]),
            long=compare([r for r in rows if r["length"] > 10]),
            rows=rows,
        ),
    )
    print(stats["hits"], stats["shared_gain"])
    for a, z in stats["tests"].items():
        print(a, z["pp"], z["ci"], z["p"], z["gain"], z["loss"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
