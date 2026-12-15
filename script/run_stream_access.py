"""Archive-only decision study, rank every prompt before interval evaluation."""

from pathlib import Path
from collections import Counter, defaultdict
import time, sys, resource
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Expanded
from script_core.stream_access import route
from script.audit_lv_endpoint import allocations
from script.report_lv_change_pairs import test


def plan(d):
    assert (
        reader.sha(d / "design.json")
        == "e90152cf5a5bad3e46d4f1d02999db1d3c32267b7c2d6d37d1bceddfac0cbeee"
    )
    spec = read(d / "design.json")
    dense, src, alt = [ROOT / spec[k] for k in ("continuous", "sparse", "text")]
    jobs = read(alt / "jobs.json")
    seal = read(alt / "seal.json")
    assert (
        reader.sha(alt / "jobs.json") == seal["jobs"]
        and reader.sha(alt / "text.npz") == seal["sha"]
    )
    with np.load(alt / "text.npz") as z:
        vectors = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    baseline = read(src / "assignments.json")
    data = {}
    costs = {}
    streams = read(dense / "gpu/protocol.json")["streams"]
    for k, v in read(src / "sealed.json")["results"].items():
        f = dense / "gpu/shards/s0" / (k + ".npz")
        p = src / "states" / k
        assert (
            reader.sha(p) == v["sha"]
            and reader.sha(f) == read(dense / "verified" / (k + ".json"))["input"]
        )
        with np.load(f) as z:
            keys, ts = z["keys"], z["ts"]
        obj = Expanded.restore(p.read_bytes())
        ids = sorted(obj.images.ordinal(i) for i in range(169))
        assert all(obj.evidence(i)[-768:] == keys[i].tobytes() for i in ids)
        assert np.array_equal(ts, obj.records()["ms"])
        pos = {int(t): i for i, t in enumerate(ts)}
        us = sorted(u for u, x in jobs.items() if x["key"] == k)
        size = len(ts) * (768 + 4 + 8)
        info = costs[k] = dict(
            n=len(ts),
            index_bytes=size,
            stream_sha=streams[k]["sha"],
            file_bytes=(dense / "gpu/tapes" / k).stat().st_size,
        )
        if not us:
            continue
        base = [[pos[round(t * 1000)] for t in baseline[u]["times"]["E"]] for u in us]
        embeds = np.stack([[vectors[t] for t in jobs[u]["text"]] for u in us])
        tick = time.process_time()
        plans = route(
            keys, embeds, ids, base, [(i + 1) % len(us) for i in range(len(us))]
        )
        info["cpu"] = time.process_time() - tick
        for u, a in zip(us, plans):
            data[u] = dict(key=k, **a)
    assert len(data) == 1096
    write(d / "access.json", data)
    write(
        d / "seal.json",
        dict(
            sha=reader.sha(d / "access.json"),
            costs=costs,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(len(data), sum(a["trigger"] for a in data.values()))


def report(d):
    seal = read(d / "seal.json")
    assert reader.sha(d / "access.json") == seal["sha"]
    data = read(d / "access.json")
    spec = read(d / "design.json")
    _, _, dense = sources(ROOT / spec["sparse"])
    labels = ROOT / read(dense / "design.json")["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    cache = {}
    groups = defaultdict(list)
    rows = []
    for row in read(labels)["rows"]:
        if row["clock"] or not row["interval"]:
            continue
        u = row["uid"]
        a = data[u]
        k = a["key"]
        lo, hi = row["interval"]
        if k not in cache:
            with np.load(dense / "gpu/shards/s0" / (k + ".npz")) as z:
                cache[k] = z["ts"] / 1000
        ts = cache[k]
        h = {b: int(any(lo <= ts[i] < hi for i in a[b])) for b in "EDMUX"}
        g = a["trigger"]
        h.update(G=h["M"] if g else h["E"], F=h["D"] if g else h["E"])
        groups[k].append((g, h["M"] - h["E"]))
        rows.append(dict(uid=u, key=k, trigger=g, extra=a["extra"], **h))
    assert len(rows) == 1089
    totals = {a: sum(r[a] for r in rows) for a in "EDMUXGF"}
    assert totals["E"] == 431
    tests = {
        ab: test([r["key"] for r in rows], [r[ab[0]] - r[ab[1]] for r in rows])
        for ab in ("GE", "ME", "DE", "MD", "MX", "GF")
    }
    dist = Counter({0: 1})
    for group in groups.values():
        q = allocations([(x, 0) for _, x in group], sum(g for g, _ in group), 0)
        new = Counter()
        for i, n in dist.items():
            for j, m in q.items():
                new[i + j] += n * m
        dist = new
    net = totals["G"] - totals["E"]
    n = sum(dist.values())
    trig = dict(
        questions=sum(r["trigger"] for r in rows),
        extra=sum(r["extra"] for r in rows if r["trigger"]),
        expected_net=sum(i * m for i, m in dist.items()) / n,
        p=sum(m for i, m in dist.items() if i >= net) / n,
    )
    print(totals, trig, [(a, t["gain"], t["loss"], t["p"]) for a, t in tests.items()])
    write(d / "report.json", dict(totals=totals, tests=tests, trigger=trig, rows=rows))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    plan(d)
    report(d)
