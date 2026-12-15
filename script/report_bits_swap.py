"""Isolate precision differences on otherwise common paired readouts."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_capacity_order import check, metrics
from script.run_bits_swap import DESIGN, collect, read, reader, write


def pair_scores(base, changed, y, z, identical):
    scores = {}
    for mode, pred in changed.items():
        if identical:
            if mode == "C":
                assert pred[0] == pred[1]
            if mode == "S":
                assert pred == base[::-1]
        v, _ = metrics(*pred, y, z)
        v["score_changes"] = sum(a != b for a, b in zip(base, pred, strict=True))
        v["argmax_changes"] = sum(
            int(np.argmax(a) != np.argmax(b)) for a, b in zip(base, pred, strict=True)
        )
        if identical and mode == "C":
            assert v["common_rule"] == 0 and v["signed"] == 0
        scores[mode] = v
    return scores


def run(root):
    prior, tasks, mapping, qa, assign, sha = collect(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert read(d / "protocol.json")["trace"] == sha
    assert read(d / "assignments.json") == mapping and read(d / "cases.json") == tasks
    assert read(d / "control/queue_status.json")["state"] == "complete"
    f = d / "shards/s0"
    assert read(f / "progress.json")["completed"] == len(tasks)
    got = {k: read(f / (k + ".json")) for k in tasks}
    anchor = next(iter(tasks))
    assert all(
        got[anchor][a]["raw"] == tasks[anchor]["archived"][a]["raw"] for a in "NB"
    )
    parent = read(qa / "report.json")
    assert (
        parent["complete"] and parent["design"] == read(root / "design.json")["qa_sha"]
    )
    old = {r["uid"]: r for r in parent["rows"]}
    _, _, meta = check(prior, "7b")
    rows = {}
    for u, m in mapping.items():
        q = meta[u]
        y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        rows[u] = {"identical": m["identical"], "positions": m["positions"]}
        for a in "NB":
            raw = {tag: [] for tag in "PSC"}
            for j, b in enumerate("AB"):
                uid = u + "_" + b
                loc = assign[uid]["P"]
                ref = read(prior / "7b/shards/s0" / (uid + ".json"))["E" + a]
                orig = read(qa / "7b/shards/s0" / (loc + ".json"))[a] if loc else ref
                raw["P"].append(orig["raw"])
                for tag in "SC":
                    k = m[tag][j]
                    r = got[k][a] if k else orig
                    assert r["image_tokens"] == 672 and r["tokens"] == ref["tokens"]
                    raw[tag].append(r["raw"])
            vals = pair_scores(raw["P"], raw, y, z, m["identical"])
            assert all(vals["P"][k] == v for k, v in old[u]["P" + a].items())
            rows[u][a] = vals
    summary = {}
    for subset in ("all", "identical", "affected"):
        ids = [
            u
            for u in old
            if subset == "all"
            or (u in rows and (subset == "affected" or rows[u]["identical"]))
        ]
        stats = {"pairs": len(ids)}
        for a in "NB":
            for tag in "PSC":
                values = [
                    rows[u][a][tag] if u in rows else old[u]["P" + a] for u in ids
                ]
                stats[tag + a] = {
                    k: sum(r.get(k, 0) for r in values)
                    for k in (
                        "first",
                        "common_rule",
                        "signed",
                        "score_changes",
                        "argmax_changes",
                    )
                }
        summary[subset] = stats
    assert [summary[k]["pairs"] for k in ("all", "identical", "affected")] == [
        350,
        3,
        19,
    ]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "summary": summary,
            "rows": rows,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    qa = ROOT / read(root / "design.json")["qa"]
    if a.watch:
        while True:
            states = [
                read(d / "7b/control/queue_status.json")["state"] for d in (qa, root)
            ]
            if "failed" in states:
                raise RuntimeError(states)
            if states == ["complete", "complete"] and (qa / "report.json").is_file():
                break
            time.sleep(20)
    run(root)
