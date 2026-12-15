"""Score stored thumbnail pairs from field values. Labels enter only after selection."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, write, reader, sources
from script_core.lv_span import Span
from script_core.lv_dispute import Dispute, ordinal
from script_core.lv_journal import CUTS
from script.report_lv_change_pairs import test


def select(obj, text):
    grid = {obj.images.ordinal(j) for j in range(169)}
    all_pairs = [tuple(map(ordinal, p)) for p in obj.pairs()]
    valid = [p for p in all_pairs if not grid.intersection(p)]

    def stamp(i):
        return obj.at(i)[0] / 1000

    stored = sorted(stamp(t) for t in grid.union(*all_pairs))
    if not valid:
        return stored, [], [None] * len(text), []
    centered = obj.matrix().astype(float)
    for l, h in zip(CUTS, CUTS[1:]):
        centered[l:h] -= centered[l:h].mean(axis=0)
    vectors = []
    for pair in valid:
        codes = [base + v for i in pair for base, v in zip(CUTS, obj.at(i)[1:6])]
        vectors.append(centered[codes].mean(axis=0))
    q = text.astype(float)
    scores = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ np.stack(vectors).T
    return (
        stored,
        [list(map(stamp, p)) for p in valid],
        scores.argmax(axis=1).tolist(),
        scores.tolist(),
    )


def run(root):
    assert (
        reader.sha(root / "read_design.json")
        == "c68665b188a15bb10bd1b76c3e465d8c7182d92b9f8646ddee207c5908bfd25c"
    )
    spec = read(root / "design.json")
    grid = ROOT / spec["source"]
    _, _, dense = sources(grid)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    folders = dict(P=ROOT / spec["prior"], S=root, W=root)
    seals = {a: read(d / "sealed.json")["results"] for a, d in folders.items()}
    selected = {}
    catalog = {}
    cpu = {a: 0.0 for a in folders}
    for k in seals["W"]:
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        catalog[k] = {}
        for a, d in folders.items():
            path = d / "states" / (k + "_" + a)
            assert reader.sha(path) == seals[a][k]["sha"][a]
            x = (Dispute if a == "P" else Span).restore(path.read_bytes())
            start = time.process_time()
            stored, pairs, index, scores = select(x, text)
            cpu[a] += time.process_time() - start
            catalog[k][a] = dict(stored=stored, pairs=pairs)
            for j, u in enumerate(ids):
                selected.setdefault(u, {})[a] = dict(
                    index=index[j], scores=scores[j] if pairs else []
                )
    assert (
        reader.sha(grid / "report.json") == read(root / "read_design.json")["grid_sha"]
    )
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
    for r in read(grid / "report.json")["rows"]:
        u, k = r["uid"], r["key"]
        lo, hi = intervals[u]

        def hit(times):
            return int(any(lo <= t < hi for t in times))

        large = r["times"]["E"]
        assert hit(large) == r["E"]
        row = dict(uid=u, key=k, E=r["E"], grid=r["stored"], large=large)
        for a in folders:
            c = catalog[k][a]
            p = c["pairs"]
            decision = selected[u][a]
            times = large[:14] + p[decision["index"]] if p else large
            assert len(set(times)) == 16
            row[a] = dict(
                **decision,
                selected=times,
                stored=hit(c["stored"]),
                hit=hit(times),
                uniform=(
                    sum(hit(large[:14] + pair) for pair in p) / len(p) if p else r["E"]
                ),
                oracle=hit(large[:14] + sum(p, [])) if p else r["E"]
            )
        rows.append(row)
    assert len(rows) == len(intervals) == 1089
    totals = {
        a: {
            m: sum(r[a][m] for r in rows)
            for m in ("stored", "hit", "uniform", "oracle")
        }
        for a in folders
    }
    stat = test([r["key"] for r in rows], [r["W"]["hit"] - r["E"] for r in rows])
    print(totals, stat, cpu)
    write(
        root / "read.json",
        dict(totals=totals, stat=stat, cpu=cpu, rows=rows, catalog=catalog),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
