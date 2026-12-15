"""Post hoc sensitivity to multiple options, ties and pairwise decision threshold."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_orientation import inputs, read, write, reader
from script.check_twin_orientation import independent
from script.report_twin_ledger import paired


def run(root):
    src, meta, _ = inputs(root)
    report = read(root / "report.json")
    assert reader.sha(root / "report.json") == read(root / "checked.json")["report"]
    rows = []
    for r in report["rows"]:
        u = r["uid"]
        q = meta[u]
        gold = [ord(q["answer_" + b]) - 65 for b in "ab"]
        scores = []
        for b in "AB":
            p = src / "7b/shards/s0" / (u + "_" + b + ".json")
            assert reader.sha(p) == report["scores"][u + "_" + b]
            v = read(p)
            f, rev = [independent(v[a]["raw"]) for a in "PB"]
            scores.append(dict(P=f, anti=f - rev))
        row = dict(uid=u, stem=r["stem"], task=q["task"], options=len(q["options"]))
        for a in ["P", "anti"]:
            mat = np.stack([s[a] for s in scores])
            winner = mat == mat.max(1, keepdims=True)
            signed = mat[0, gold] - mat[1, gold]
            row[a] = dict(
                strict=int(all(m[g] and m.sum() == 1 for m, g in zip(winner, gold))),
                tie=int(any(winner.sum(1) > 1)),
                assignment=0.5 + 0.5 * float(np.sign(signed[0] - signed[1])),
                pair=r["both"][a],
                single=r["branch"][a] * 2,
            )
        rows.append(row)
    stats = {}
    for task in ["EOR", "HSR"]:
        for group in ["all", "two", "more"]:
            part = [
                r
                for r in rows
                if r["task"] == task
                and (group == "all" or (r["options"] == 2) == (group == "two"))
            ]
            key = task + group
            summary = {
                a: {f: sum(r[a][f] for r in part) for f in part[0][a]}
                for a in ["P", "anti"]
            }
            print(key, len(part), summary)
            tests = {
                f: paired(
                    [r["stem"] for r in part], [r["anti"][f] - r["P"][f] for r in part]
                )
                for f in ["strict", "assignment", "pair"]
            }
            stats[key] = dict(n=len(part), summary=summary, tests=tests)
    write(
        root / "sensitivity.json",
        dict(report=reader.sha(root / "report.json"), rows=rows, stats=stats),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
