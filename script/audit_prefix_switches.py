"""Descriptive, post-selection cross-tabulation of answer and hit changes."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import inputs, read, reader, write
from script_core.clock_query import target


def tabulate(rows, left, right):
    result = {}
    for first in (0, 1):
        for last in (0, 1):

            def hit(row, arm):
                val = row["hits"][arm]
                return int(val[1] if isinstance(val, list) else val)

            subset = [r for r in rows if (hit(r, left), hit(r, right)) == (first, last)]
            changes = [r["ok"][right] - r["ok"][left] for r in subset]
            result[str(first) + str(last)] = {
                "n": len(subset),
                "gained": changes.count(1),
                "lost": changes.count(-1),
                "net": sum(changes),
            }
    assert sum(r["n"] for r in result.values()) == len(rows)
    return result


def run(root, options):
    src = root / "gpu"
    p = read(src / "protocol.json")
    cases, labels, _ = inputs(Path(p["base"]), Path(p["source"]))
    ids = {
        u for c in cases.values() for u in c["early"] if target(c["stems"][u]) is None
    }
    events = read(src / "report.json")["rows"]
    windows = {u: labels[u]["bounds"][1] - labels[u]["bounds"][0] for u in ids}
    counts = {}
    for lo, hi in ((1, 1), (2, 5), (6, 15), (16, 60)):
        group = [u for u, w in windows.items() if lo <= w <= hi]
        counts[f"{lo}-{hi}"] = {
            "n": len(group),
            **{
                a: [sum(events[u][a][j] for u in group) for j in (0, 1)]
                for a in ("E30", "S600", "L600")
            },
        }
    assert sum(r["n"] for r in counts.values()) == len(ids)
    obj = {
        "at": reader.now(),
        "no_clock": len(ids),
        "width": counts,
        "medians": np.median(
            [
                [cases[labels[u]["video"]]["n"], labels[u]["bounds"][1], windows[u]]
                for u in ids
            ],
            axis=0,
        ).tolist(),
    }
    data = read(root / "report.json")
    assert data["complete"] and set(labels) == {r["uid"] for r in data["rows"]}
    for a in ("S600", "E30"):
        obj[a] = tabulate(data["rows"], a, "L600")
    if options:
        exp = read(options / "report.json")
        assert exp["complete"] and ids == {r["uid"] for r in exp["rows"]}
        assert src == Path(
            read(
                Path(read(options / "part-0/protocol.json")["probe"]) / "protocol.json"
            )["src"]
        )
        for phase in ("E30", "L600"):
            obj[phase + "_spread"] = tabulate(
                exp["rows"], phase + "_solo", phase + "_spread"
            )
    print(obj)
    write((options or root) / "switches.json", obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--options", type=Path)
    a = p.parse_args()
    run(a.out.resolve(), a.options.resolve() if a.options else None)
