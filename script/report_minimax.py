"""Paired accuracy and reversed-interior diagnostic, paired across all tie priorities."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_scale import paired
from script.report_twin_capacity_order import interval, metrics, normalized
from script.run_minimax import BASE, DESIGN, ORDER, data, read, reader, write

PRIMARY = ("Q8-G", "Q11-Q8")


def table(keys, x, margin):
    assert x.shape == (len(keys), len(ORDER), 720)
    result = {}
    for pair in (*PRIMARY, "Q9-Q8", "Q11-Q9", "F-Q11", "F-G", "Q11-G"):
        j, k = [ORDER.index(a) for a in pair.split("-")]
        y = x[:, j] - x[:, k]
        scores = y.sum(axis=0)
        result[pair] = {
            "common_rule": paired(keys, y.mean(axis=1)),
            "default": interval(keys, y[:, 0]),
            "margin": interval(keys, margin[:, j] - margin[:, k]),
            "priority_range": [int(scores.min()), int(scores.max())],
        }
    return result


def passes(stats):
    return {
        p: s["ci975"][0] > 0 and s["sign_p"] < 0.025
        for p in PRIMARY
        for s in [stats[p]["common_rule"]]
    }


def analyze(root, mode):
    prior, prev, tasks, routes, groups, meta = data(root, mode)
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    p = read(d / "protocol.json")
    assert p["parent"] == reader.sha(prior / (mode + "_report.json"))
    assert p["previous"] == reader.sha(prev / "frozen_hashes.json")
    assert tasks == read(d / "cases.json") and routes == read(d / "routes.json")
    assert read(d / "control/queue_status.json")["state"] == "complete"
    f = d / "shards/s0"
    assert read(f / "progress.json")["completed"] == len(tasks) == p["questions"]
    anchor = next(iter(tasks))
    gate = read(f / (anchor + ".json"))
    assert all(gate[a]["raw"] == tasks[anchor]["archived"][a]["raw"] for a in "NB")
    earlier = read(prev.parent / "report.json")
    assert earlier["complete"] and earlier["design"] == reader.sha(
        prev.parent / "design.json"
    )
    old = {r["uid"]: r for r in earlier["rows"]}
    changes = {m: {"N": 0, "B": 0} for m in ORDER}
    rows = []
    rules = []
    for g, ids in groups.items():
        for pair in ids:
            q = meta[pair]
            y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
            row = {"uid": pair, "group": g, "stem": normalized(q)}
            arms = []
            for b in "AB":
                u = pair + "_" + b
                v = read(prior / mode / "shards/s0" / (u + ".json"))
                scores = {}
                for tag in ORDER:
                    source, key = routes[u][tag]["route"]
                    if source != "raw":
                        folder = prev if source == "old" else d
                        got = read(folder / "shards/s0" / (key + ".json"))
                    for a in "NB":
                        ref = v[BASE.get(tag, "E") + a]
                        r = v[key + a] if source == "raw" else got[a]
                        assert (
                            ref["tokens"] == r["tokens"]
                            and r["image_tokens"] == 672
                            and len(r["raw"]) == len(q["options"])
                        )
                        scores[tag + a] = r["raw"]
                        changes[tag][a] += int(
                            np.argmax(r["raw"]) != np.argmax(ref["raw"])
                        )
                arms.append(scores)
            votes = []
            for a in "NB":
                cut = []
                for tag in ORDER:
                    k = tag + a
                    row[k], v = metrics(arms[0][k], arms[1][k], y, z)
                    if tag in ("F", "G"):
                        assert row[k] == old[pair][k]
                    cut.append(v)
                votes.append(cut)
            rows.append(row)
            rules.append(votes)
    keys = [r["stem"] for r in rows]
    assert len(rows) == 350 and len(set(keys)) == 329
    x = np.array(rules, int)
    margin = np.array(
        [[[r[t + a]["signed"] for t in ORDER] for a in "NB"] for r in rows]
    )
    stats = {a: table(keys, x[:, j], margin[:, j]) for j, a in enumerate("NB")}
    stats["order"] = table(keys, x[:, 0] - x[:, 1], margin[:, 0] - margin[:, 1])
    total = {
        t + a: {k: sum(r[t + a][k] for r in rows) for k in ("first", "common_rule")}
        for t in ORDER
        for a in "NB"
    }
    write(
        root / (mode + "_report.json"),
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "passed": any(passes(stats["N"]).values()),
            "tests": passes(stats["N"]),
            "totals": total,
            "answer_changes": changes,
            "stats": stats,
            "rows": rows,
        },
    )
    print(total, passes(stats["N"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    a = p.parse_args()
    analyze(a.out.resolve(), a.mode)
