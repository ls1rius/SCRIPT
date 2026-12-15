"""Rank 169 live keys using the question and symmetric option summaries."""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Expanded
from script_core.lv_rankfit import unit
from script.report_lv_change_pairs import test


def standard(scores):
    return (scores - scores.mean(-1, keepdims=True)) / scores.std(
        -1, keepdims=True
    ).clip(1e-10)


def plans(keys, txt):
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    score = standard((unit(txt) @ unit(unique).T)[..., inverse.reshape(-1)])
    q = score[:, 0]
    v = score[:, 1:]
    mean = v.mean(1)
    best = v.max(1)
    shuffled = np.roll(mean, -1, axis=0)
    ranking = {
        k: np.argsort(-val, kind="stable", axis=-1)
        for k, val in dict(
            Q=q,
            A=q + 0.5 * mean,
            X=q + 0.5 * shuffled,
            M=q + 0.5 * best,
            C=q + 0.5 * (best - mean),
        ).items()
    }
    priority = mean.copy()
    np.put_along_axis(priority, ranking["Q"][:, :8], np.inf, axis=1)
    p = np.argsort(-priority, kind="stable", axis=-1)
    p[:, :8] = ranking["Q"][:, :8]
    ranking["P"] = p
    return ranking


def run(d):
    spec = read(d / "design.json")
    src = ROOT / spec["source"]
    _, _, dense = sources(src)
    ds = read(dense / "design.json")
    base = ROOT / ds["source"]
    assert reader.sha(base / "routes.json") == ds["routes_sha"]
    routes = read(base / "routes.json")
    seal = read(d / "seal.json")
    assert (
        reader.sha(d / "jobs.json") == seal["jobs"]
        and reader.sha(d / "text.npz") == seal["sha"]
    )
    jobs = read(d / "jobs.json")
    with np.load(d / "text.npz") as z:
        texts = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    floor = 1.0
    cpu = 0
    output = {}
    all_times = {}
    assert (
        reader.sha(src / "sealed.json")
        == "139f6a3d129fbbdec03a824ab302ce21a4812615cbd86db1bf6d649190b1ba31"
    )
    for k, v in read(src / "sealed.json")["results"].items():
        p = src / "states" / k
        assert reader.sha(p) == v["sha"]
        obj = Expanded.restore(p.read_bytes())
        ids = sorted(obj.images.ordinal(i) for i in range(169))
        ts = np.array([obj.at(i)[0] / 1000 for i in ids])
        keys = np.stack(
            [np.frombuffer(obj.evidence(i)[-768:], np.int8) for i in ids]
        ).astype(float)
        us = sorted(u for u, x in jobs.items() if x["key"] == k)
        if not us:
            continue
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            orig = dict(zip(z["uids"].tolist(), z["text"].astype(float)))
        txt = np.array([[texts[t] for t in jobs[u]["text"]] for u in us])
        cached = np.array([orig[u] for u in us])
        floor = min(floor, float((unit(cached) * unit(txt[:, 0])).sum(1).min()))
        tick = time.process_time()
        order = plans(keys, txt)
        cpu += time.process_time() - tick
        order["E"] = np.argsort(
            -(cached @ keys.T / np.linalg.norm(keys, axis=1)), axis=1, kind="stable"
        )
        for o in order.values():
            assert np.all(np.sort(o, axis=1) == np.arange(169))
        all_times[k] = ts
        for i, u in enumerate(us):
            output[u] = dict(
                key=k,
                other=us[(i + 1) % len(us)],
                arms={a: o[i].tolist() for a, o in order.items()},
            )
    print(floor, cpu, len(output))
    assert len(output) == 1096 and floor > 0.99
    write(d / "orders.json", output)
    assert (
        reader.sha(ROOT / ds["labels"])
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    reference = read(src / "assignments.json")
    rows = []
    for r in read(ROOT / ds["labels"])["rows"]:
        if r["clock"] or not r["interval"]:
            continue
        u = r["uid"]
        item = output[u]
        k = item["key"]
        ts = all_times[k]
        assert ts[item["arms"]["E"][:16]].tolist() == reference[u]["times"]["E"]
        lo, hi = r["interval"]
        good = (ts >= lo) & (ts < hi)
        ranks = {
            a: next((j + 1 for j, m in enumerate(seq) if good[m]), 170)
            for a, seq in item["arms"].items()
        }
        rows.append(dict(uid=u, key=k, shift=item["other"] != u, rank=ranks))
    assert len(rows) == 1089
    ranks = {a: np.array([r["rank"][a] for r in rows]) for a in order}
    totals = {
        a: [int(sum(m <= j)) for j in (1, 8, 16, 32, 169)] for a, m in ranks.items()
    }
    hits = {a: (m <= 16).astype(int) for a, m in ranks.items()}
    tests = {
        a + b: test([r["key"] for r in rows], hits[a] - hits[b])
        for a, b in ("AQ", "AX", "AE", "QE", "MQ", "CQ", "PQ", "XQ")
    }
    print(totals)
    print([(k, v["gain"], v["loss"], v["p"]) for k, v in tests.items()])
    write(
        d / "report.json",
        dict(floor=floor, cpu=cpu, totals=totals, tests=tests, rows=rows),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
