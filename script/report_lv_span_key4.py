"""Frozen candidate and selection audit, followed by timed-question scoring."""

from pathlib import Path
import sys, time, math
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, write, reader, sources
from script_core.lv_span_key4 import Keyed, ordinal
from script_core.lv_span import Span
from script.read_lv_span import select
from script.report_lv_change_pairs import test


def choose(x, text):
    start = time.process_time()
    large = {
        x.images.ordinal(j): np.frombuffer(x.images.slot(j)[-768:], np.int8)
        for j in range(169)
    }
    keys = x.thumbnails()
    keys.update(large)
    order = sorted(keys)
    times = [x.at(i)[0] / 1000 for i in order]
    ix = {i: j for j, i in enumerate(order)}
    grid = [ix[i] for i in sorted(large)]
    pairs = [
        [ix[ordinal(t)] for t in pair]
        for pair in x.pairs()
        if all(ordinal(t) not in large for t in pair)
    ]
    assert pairs
    q = text.astype(float)
    mat = np.stack([keys[i] for i in order]).astype(float)
    scores = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (
        mat / np.linalg.norm(mat, axis=1, keepdims=True)
    ).T
    base = np.array(grid)[np.argsort(-scores[:, grid], kind="stable")[:, :16]]
    top = np.argsort(-scores, kind="stable")[:, :16]
    idx = scores[:, pairs].max(axis=2).argmax(axis=1)
    keyed = np.column_stack([base[:, :14], np.array(pairs)[idx]])
    elapsed = time.process_time() - start
    stored, eligible, choice, _ = select(x, text)
    assert stored == times and eligible == [[times[j] for j in p] for p in pairs]
    proto = np.column_stack([base[:, :14], np.array(pairs)[choice]])
    return (
        dict(times=times, grid=grid, pairs=pairs),
        scores,
        dict(E=base, K=keyed, J=top, F=proto),
        elapsed,
    )


def run(root):
    spec = read(root / "design.json")
    old = ROOT / spec["span"]
    for f, sha in spec["span_sha"].items():
        assert reader.sha(old / f) == sha
    _, _, dense = sources(ROOT / spec["source"])
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    seals = read(root / "sealed.json")["results"]
    before = read(old / "sealed.json")["results"]
    assert seals.keys() == before.keys() and len(seals) == 83
    chosen = {}
    catalogs = {}
    stats = Counter()
    cpu = Counter()
    for k, v in seals.items():
        for name in ("n", "resumes", "minimum", "small", "commits", "dropped"):
            assert v[name] == before[k][name]
        stats.update(v["stats"])
        stats.update(n=v["n"], commits=v["commits"])
        cpu.update(v["cpu"])
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        catalogs[k] = {}
        for a in "SW":
            path = root / "states" / (k + "_" + a)
            ref = old / "states" / path.name
            assert (
                reader.sha(path) == v["sha"][a]
                and reader.sha(ref) == before[k]["sha"][a]
            )
            x = Keyed.restore(path.read_bytes())
            y = Span.restore(ref.read_bytes())
            assert x.stripped() == y.stripped()

            def ords(obj):
                return [tuple(map(ordinal, p)) for p in obj.pairs()]

            assert ords(x) == ords(y)
            data = b"".join(x.images.data[l:h] for l, h in x.regions())
            assert not any(data[len(x.unpack()[0]) :])
            catalog, scores, picks, t = choose(x, text)
            cpu["select" + a] += t
            catalogs[k][a] = catalog
            for j, u in enumerate(ids):
                selected = {
                    m: [catalog["times"][i] for i in pos[j]] for m, pos in picks.items()
                }
                assert all(len(set(s)) == 16 for s in selected.values())
                row = chosen.setdefault(u, dict(key=k, uid=u))
                assert a not in row and row["key"] == k
                row[a] = dict(selected=selected, scores=scores[j].tolist())
    write(root / "choices.json", dict(catalogs=catalogs, chosen=chosen))
    prior = read(old / "read.json")
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    intervals = {
        r["uid"]: r["interval"]
        for r in read(labels)["rows"]
        if not r["clock"] and r["interval"]
    }
    rows = []
    for r in prior["rows"]:
        u, k = r["uid"], r["key"]
        lo, hi = intervals[u]
        out = dict(key=k, uid=u, E=r["E"])
        for a in "SW":
            p = chosen[u][a]["selected"]
            assert p["E"] == r["large"] and p["F"] == r[a]["selected"]
            for m, ts in p.items():
                out[a + m] = int(any(lo <= t < hi for t in ts))
            assert out[a + "F"] == r[a]["hit"] and out[a + "E"] == r["E"]
            cat = catalogs[k][a]
            grid = {cat["times"][i] for i in cat["grid"]}
            out[a + "tiny"] = len(set(p["J"]) - grid)
        rows.append(out)
    assert len(rows) == len(intervals) == 1089
    totals = {m: sum(r[m] for r in rows) for m in rows[0] if m not in ("key", "uid")}
    tests = {
        a + "-" + b: test([r["key"] for r in rows], [r[a] - r[b] for r in rows])
        for a, b in (
            ("SK", "SF"),
            ("WK", "WF"),
            ("SK", "E"),
            ("WK", "E"),
            ("SJ", "E"),
            ("WJ", "E"),
        )
    }
    n = stats["n"]
    averages = {
        k: stats[k] / n for k in ("old_mse", "new_mse", "old_bytes", "new_bytes", "cos")
    }
    for k in ("old", "new"):
        averages[k + "_psnr"] = 10 * math.log10(255**2 / averages[k + "_mse"])
    print(totals, tests["SK-SF"], averages, cpu)
    write(
        root / "report.json",
        dict(
            choices=reader.sha(root / "choices.json"),
            stats=stats,
            averages=averages,
            cpu=cpu,
            totals=totals,
            tests=tests,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
