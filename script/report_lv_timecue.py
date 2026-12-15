"""Question-only half selection, followed by interval scoring and cue permutations."""

from pathlib import Path
import sys
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Expanded
from script_core.lv_timecue import route
from script.report_lv_change_pairs import test


def perm(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r["key"]].append(r)
    sims = np.zeros(20000, int)
    expected = 0.0
    actual = 0
    rng = np.random.default_rng(1214)
    changed = 0
    for g in groups.values():
        mat = np.array([r["hits"] for r in g])
        a = np.array([r[field] for r in g])
        idx = np.arange(len(a))
        actual += int(mat[idx, a].sum())
        expected += float(mat[:, a].sum() / len(a))
        sims += mat[idx, rng.permuted(np.tile(a, (len(sims), 1)), axis=1)].sum(1)
        changed += int(len(set(a)) > 1)
    return dict(
        actual=actual,
        expected=expected,
        changed_groups=changed,
        p=float((1 + (sims >= actual).sum()) / (len(sims) + 1)),
    )


def run(d):
    assert (
        reader.sha(d / "design.json")
        == "36fa08d04f0f539476a066d2b54383819c58adcd0cbc52e4953dfb865452fa83"
    )
    spec = read(d / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "sealed.json") == spec["seal"]
    _, _, dense = sources(src)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert (
        reader.sha(base / "routes.json") == cfg["routes_sha"]
        and reader.sha(base / "gpu/queries.json") == spec["queries"]
    )
    questions = read(base / "gpu/queries.json")
    routes = read(base / "routes.json")
    plans = {}
    for k, v in read(src / "sealed.json")["results"].items():
        p = src / "states" / k
        assert reader.sha(p) == v["sha"]
        obj = Expanded.restore(p.read_bytes())
        cutoff = (obj.at(0)[0] + obj.at(v["n"] - 1)[0]) / 2000
        ids = sorted(obj.images.ordinal(j) for j in range(169))
        times = np.array([obj.at(i)[0] / 1000 for i in ids])
        keys = np.stack(
            [np.frombuffer(obj.evidence(i)[-768:], np.int8) for i in ids]
        ).astype(float)
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            uids = z["uids"].tolist()
            scores = z["text"].astype(float) @ keys.T / np.linalg.norm(keys, axis=1)
        for u, line in zip(uids, scores, strict=True):
            kind, side = route(questions[k][u])
            order = np.argsort(-line, kind="stable")
            selections = [
                order[:16],
                order[times[order] < cutoff][:16],
                order[times[order] >= cutoff][:16],
            ]
            assert all(len(x) == 16 for x in selections)
            plans[u] = dict(
                uid=u,
                key=k,
                kind=kind,
                absolute=side if kind == "absolute" else 0,
                broad=side,
                mid=cutoff,
                times=[times[x].tolist() for x in selections],
            )
    write(d / "choices.json", plans)
    assert reader.sha(src / "report.json") == spec["report"]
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
    counts = defaultdict(Counter)
    for ref in read(src / "report.json")["rows"]:
        p = plans[ref["uid"]]
        assert p["times"][0] == ref["times"]["E"] and p["key"] == ref["key"]
        lo, hi = intervals[p["uid"]]
        hits = [int(any(lo <= t < hi for t in ts)) for ts in p["times"]]
        assert hits[0] == ref["E"]
        r = dict(p, hits=hits)
        rows.append(r)
        g = counts[p["kind"]]
        i = p["broad"]
        g.update(
            n=1,
            base=hits[0],
            routed=hits[i],
            early=hits[1],
            late=hits[2],
            gain=int(hits[i] > hits[0]),
            loss=int(hits[i] < hits[0]),
        )
        if i:
            g["correct_half"] += int(
                (i == 1 and lo < p["mid"]) or (i == 2 and hi > p["mid"])
            )
            g["first_cue"] += int(i == 1)
    assert len(rows) == len(intervals) == 1089
    stats = {}
    for field in ("absolute", "broad"):
        stat = test(
            [r["key"] for r in rows], [r["hits"][r[field]] - r["hits"][0] for r in rows]
        )
        stats[field] = dict(test=stat, shuffle=perm(rows, field))
    print(dict(counts), stats)
    write(d / "report.json", dict(counts=counts, stats=stats, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
