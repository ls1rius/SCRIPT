"""Counterfactual coding schedules using actual LVBench lengths only."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write
from script_core.early_keys import GAP
from script_core.key_schedule import arrivals
from script_core.nested_memory import rank
from script_core.online_retention import spread


def simulate(events, stops, policy):
    indices = {n: e for n, e in events if n <= stops[-1]}
    todo = set()
    survivor = set(range(192))
    new = set()
    writes = 0
    costs = []
    for n in sorted(indices.keys() | set(stops)):
        if n in indices:
            new.discard(indices[n])
            todo.discard(indices[n])
            new.add(n - 1)
            todo.add(n - 1)
            if policy == "fixed" and len(todo) > 48:
                todo.difference_update(sorted(todo, key=rank)[:16])
                writes += 16
            if policy == "early" and len(todo & survivor) >= 16:
                todo.difference_update(sorted(todo & survivor, key=rank)[:16])
                writes += 16
            assert len(todo) <= 48
        if n in stops:
            assert writes + len(todo) == len(new)
            q = (len(todo) + 15) // 16 * 16
            costs.append((writes, q))
            todo.clear()
            new.clear()
            writes = 0
            survivor = set(spread(n + GAP, 192))
    return costs


def report(lengths, mode):
    events = list(arrivals(max(lengths), 192))
    stats = {}
    for k in ("fixed", "early"):
        pairs = []
        for n in lengths:
            stops = (
                sorted({192, *range(300, n, 300), n})
                if mode == "original"
                else sorted({*range(192, n, 300), n})
            )
            pairs.extend(simulate(events, stops, k))
        pre, q = map(sum, zip(*pairs))
        stats[k] = {
            "probes": len(pairs),
            "writes": pre,
            "reads": q,
            "total": pre + q,
            "histogram": dict(Counter(str(v) for _, v in pairs)),
        }
    assert stats["fixed"]["total"] == stats["early"]["total"]
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--costs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    n = list(read(a.costs)["horizons"].values())
    results = {k: report(n, k) for k in ["original", "from_fill"]}
    write(a.out, results)
    print(results)
