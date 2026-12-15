"""One evaluation of the frozen all-frame reranker after all queries complete."""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_reciprocal import boot, strict
from script.report_mid_ties import inference
from script.run_frame_relevance import DESIGN, read, reader, sources, write
from script_core.frame_relevance import select
from script_core.packet_key8 import Key8
from script_core.reciprocal_read import disjoint


def select_all(root, check):
    jobs, paths = sources(root)
    d = root / "7b"
    f = d / "shards/s0"
    reader.clean.verify(d)
    assert jobs == read(d / "queries.json") and reader.sha(d / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    spec = read(src / "design.json")
    old = read(src / "7b/routes.json")
    control = read(f / "gate.json")
    assert (
        control["reverse_batch"] and control["repeat"] and control["image_tokens"] == 84
    )
    if not check:
        assert (
            read(d / "control/queue_status.json")["state"] == "complete"
            and read(f / "progress.json")["completed"] == 1096
        )
    output = {}
    for k, g in jobs.items():
        assert (d / "banks" / ("index_" + k)).resolve(strict=True) == paths[k]
        times = Key8.restore(paths[k].read_bytes()).times()
        z = read(ROOT / spec["index"] / "gpu/shards/s0" / (k + ".json"))
        assert times == z["times"]
        for u in g:
            path = f / (u + ".json")
            if check and not path.exists():
                continue
            row = read(path)
            assert (
                row["key"] == k and row["times"] == times and 84 < row["tokens"] < 512
            )
            clip = z["key8"][z["uids"].index(u)]
            r = select(clip, row["logits"])
            assert sorted(times[j] for j in r["raw"][:16]) == old[u]["routed"]["K"]
            assert all(len(set(t[:16])) == 16 for t in r.values())
            output[u] = {
                "key": k,
                "seconds": row["seconds"],
                "choices": {a: [times[i] for i in v] for a, v in r.items()},
            }
    return jobs, output


def evaluate(jobs, output, spans):
    methods = list(next(iter(output.values()))["choices"])
    readings = []
    pairs = []
    for k, g in jobs.items():
        ids = [u for u in g if spans[u]]
        assert len(g) > 1
        counts = {}
        for u in ids:
            lo, hi = spans[u]
            counts[u] = {}
            measures = {}
            for m in methods:
                counts[u][m] = {
                    v: int(any(lo <= x < hi for x in output[v]["choices"][m][:16]))
                    for v in g
                }
                own = counts[u][m][u]
                donor = (sum(counts[u][m].values()) - own) / (len(g) - 1)
                t = output[u]["choices"][m]
                measures[m] = {
                    "own": own,
                    "donor": donor,
                    "match": own - donor,
                    **{
                        str(n): int(any(lo <= x < hi for x in t[:n]))
                        for n in [1, 4, 8, 16, 32]
                        if n <= len(t)
                    },
                }
            assert all(measures[m]["16"] == measures[m]["own"] for m in methods)
            readings.append({"key": k, "uid": u, **measures})
        for u, v in combinations(ids, 2):
            if not disjoint(spans[u], spans[v]):
                continue
            pairs.append(
                {
                    "key": k,
                    **{
                        m: strict(
                            counts[u][m][u],
                            counts[v][m][v],
                            counts[u][m][v],
                            counts[v][m][u],
                        )
                        for m in methods
                    },
                }
            )
    return readings, pairs


def report(root, check):
    jobs, output = select_all(root, check)
    if check:
        print("input and logit checks only", len(output))
        return
    assert len(output) == 1096
    cfg = read(root / "design.json")
    ann = ROOT / cfg["labels"]
    assert reader.sha(ann) == cfg["labels_sha"]
    spans = {z["uid"]: z["interval"] for z in read(ann)["rows"]}
    write(root / "selections.json", output)
    rows, pairs = evaluate(jobs, output, spans)
    assert (
        len(rows) == 1089 and len(pairs) == 5809 and sum(z["raw"] for z in pairs) == 305
    )
    src = ROOT / cfg["source"]
    base = ROOT / read(src / "design.json")["index"] / "gpu/shards/s0"
    ref = {r["uid"]: r["KN"] for r in read(src / "verified.json")["rows"]}
    stored = {}
    for k, g in jobs.items():
        times = read(base / (k + ".json"))["times"]
        for u in g:
            if spans[u]:
                lo, hi = spans[u]
                stored[u] = sum(lo <= x < hi for x in times)
    assert all(r["raw"]["own"] == ref[r["uid"]] for r in rows)
    keys = np.array([r["key"] for r in rows])
    n = np.array([stored[r["uid"]] for r in rows])
    stats = {}
    for m in next(iter(output.values()))["choices"]:
        delta = np.array([r[m]["own"] - r["raw"]["own"] for r in rows])
        stats[m] = {
            "hits": {
                tag: sum(r[m][tag] for r in rows) for tag in rows[0][m] if tag.isdigit()
            },
            "groups": {
                tag: {
                    "n": int(mask.sum()),
                    "gain": int((delta[mask] > 0).sum()),
                    "loss": int((delta[mask] < 0).sum()),
                    "comparison": inference(keys[mask], delta[mask]),
                }
                for tag, mask in [
                    ("all", n >= 0),
                    ("single", n == 1),
                    ("multiple", n > 1),
                    ("none", n == 0),
                ]
            },
            "match": boot(
                keys, np.array([r[m]["match"] - r["raw"]["match"] for r in rows])
            ),
            "pairs": inference(
                np.array([r["key"] for r in pairs]),
                np.array([r[m] - r["raw"] for r in pairs]),
            ),
        }
    primary = stats["fused"]["groups"]["all"]["comparison"]
    passed = primary["ci"][0] > 0 and primary["p"] < 0.05
    progress = read(root / "7b/shards/s0/progress.json")
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "passed": passed,
            "stats": stats,
            "progress": progress,
            "seconds": sum(v["seconds"] for v in output.values()),
            "rows": rows,
        },
    )
    print(primary, "QA", passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    report(a.out.resolve(), a.check)
