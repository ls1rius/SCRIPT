"""Exploratory attribution using fixed answers and stored presentation times."""

from pathlib import Path
import sys
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_victim import sources, metadata, read, write, reader
from script.check_twin_boundary import OFFSETS, covers


def main(root):
    edge, src = sources(root)
    cases = read(root / "7b/cases.json")
    ref = read(root / "report.json")
    check = read(root / "independent.json")
    assert ref["complete"] and check["report"] == reader.sha(root / "report.json")
    meta = metadata(src)
    prior = {r["uid"]: r for r in read(edge / "report.json")["rows"]}
    stats = {}
    for task in ("HSR", "EOR"):
        rows = [r for r in ref["rows"] if r["task"] == task]
        shift = {a: np.zeros(len(OFFSETS), int) for a in "PTR"}
        detail = {a: defaultdict(list) for a in "TR"}
        for r in rows:
            u = r["uid"]
            assert r["correct"]["P"] == prior[u]["correct"]["P"]
            ev = meta[u]["evidence_intervals"]
            endpoints = []
            if ev:
                local = {a: 0 for a in shift}
                for branch in "AB":
                    c = cases[u + "_" + branch]
                    for a in shift:
                        ts = [c["times"][j] for j in c["arms"][a]]
                        shift[a] += np.array(
                            [covers(ts, ev[branch], t) for t in OFFSETS]
                        )
                        local[a] += covers(ts, ev[branch])
                        if a == "P":
                            endpoints.append(
                                any(
                                    0 <= hi - t < 0.25
                                    for lo, hi in ev[branch]
                                    for t in ts
                                )
                            )
                assert all(local[a] == 2 * r["coverage"][a] for a in shift)
            for a in detail:
                delta = r["correct"]["P"] - r["correct"][a]
                if ev:
                    d = local["P"] - local[a]
                    detail[a][
                        "cover_" + ("more" if d > 0 else "less" if d < 0 else "equal")
                    ].append(delta)
                    detail[a]["end_" + str(sum(endpoints))].append(delta)
                else:
                    detail[a]["no_intervals"].append(delta)
        out = {
            a: {k: [len(v), sum(v)] for k, v in z.items()} for a, z in detail.items()
        }
        stats[task] = dict(shifts={a: x.tolist() for a, x in shift.items()}, groups=out)
        print(task, stats[task])
    write(root / "boundary.json", dict(exploratory=True, shifts=OFFSETS, stats=stats))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
