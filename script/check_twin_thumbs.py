"""Offline upper bounds. Use version indices only, never retrieve discarded imagery."""

import sys
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_thumbs import inputs, read, write, reader, ARMS, COUNT
from script_core.twin_small import Small
from script.audit_lv_answers import verify


def match(allowed, full):
    # Earliest feasible version in chronological blocks. Disjoint version intervals
    # imply choices are ordered and only one version can overlap adjacent blocks.
    used = set(full)
    for items in allowed:
        remaining = items - used
        if remaining:
            used.add(min(remaining))
    return len(full) + min(COUNT, len(used - full))


def main(root):
    small, _, _ = inputs(root)
    report = read(root / "report.json")
    stats = {a: Counter() for a in ARMS}
    keys = []
    supports = {a: [] for a in ARMS}
    for r in report["rows"]:
        k = r["key"]
        x = Small.restore((small / "states" / (k + "_P.bin")).read_bytes())
        full = {x.info(j)[0] for j in x.slots()}
        entries = [x.at(i) for i in range(r["n"])]
        v = [i - e[3] + 1 for i, e in enumerate(entries)]
        versions = sorted(set(v))
        assert len(versions) == r["versions"]
        keys.extend([r["stem"]] * len(versions))
        main = {v[i] for i in full}
        sets = [set(v[i : i + 4]) for i in range(0, len(v), 4)]
        ceiling = match(sets, main)
        grid = len(main) + min(COUNT, len(versions) - len(main), len(sets))
        for a in ARMS:
            count = stats[a]
            picks = []
            for i in range(0, len(v), 4):
                chunk = range(i, min(i + 4, len(v)))
                chosen = {
                    "F": i,
                    "A": next((t for t in chunk if v[t] == t), i),
                    "N": max(chunk, key=lambda t: entries[t][1]),
                }
                picks.append(chosen[a[0]])
            sites = set(r["arms"][a]["sites"])
            assert full <= sites and sites <= full | set(picks)
            present = {v[i] for i in sites}
            selected = {v[i] for i in picks}
            possible = len(main) + min(COUNT, len(selected - main))
            assert len(present) == r["arms"][a]["held"] <= possible <= ceiling <= grid
            count.update(
                dict(
                    versions=len(versions),
                    full=len(main),
                    slots=grid,
                    blocks=ceiling,
                    selection=possible,
                    kept=len(present),
                    last=int(v[-1] in present),
                )
            )
            supports[a].extend(int(i in present) for i in versions)
            earliest = {}
            for i in sorted(sites):
                earliest.setdefault(v[i], i)
            timed = sum(
                int(earliest.get(value, len(v)) <= i) for i, value in enumerate(v)
            )
            assert timed == r["arms"][a]["timed"]
            count["timed"] += timed
            for i, j in zip(versions, versions[1:] + [len(v)]):
                duration = "single" if j - i == 1 else "short" if j - i <= 4 else "long"
                count[duration + "_n"] += 1
                count[duration + "_held"] += int(i in present)
    for pair, t in report["tests"].items():
        verify(keys, np.subtract(supports[pair[:2]], supports[pair[2:]]), 1, t)
    print(stats["AV"])
    write(
        root / "bounds.json",
        dict(exploratory=True, report=reader.sha(root / "report.json"), stats=stats),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
