"""Check real vs displayed clocks and exposure without opening any QA scores."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_clock_query import (
    STORE,
    bank,
    choose,
    display_clock,
    grids,
    read,
    reader,
    target,
    write,
)


def audit(root):
    reader.clean.verify(root)
    labels = read(root / "evaluation.json")
    stats = {arm: [] for arm in STORE}
    for key, qs in read(root / "cases.json").items():
        p = root / "states" / key
        pool = grids(read(p / "metadata.json")["samples"], bank(p / "compressed.bin"))
        for uid, q in qs.items():
            stem = q["prompt"].split("(A)")[0].strip()
            selected = q["selections"]
            assert all(selected[a] == ts for a, ts in choose(pool, stem).items())
            assert display_clock(q, "clock192") == display_clock(q, "displaced")
            assert not set(selected["clock192"]) & set(selected["displaced"])
            bounds = labels[uid]["bounds"]
            for arm, mode in STORE.items():
                times = selected[arm]
                assert (
                    len(times) == 16
                    and sorted(set(times)) == times
                    and set(times) <= set(pool[mode])
                )
                nearest = min(abs(t - target(stem)) for t in times)
                stored = shown = None
                if bounds:
                    a, b = bounds
                    stored = any(a <= t < b for t in pool[mode])
                    shown = any(a <= t < b for t in times)
                stats[arm].append((nearest, stored, shown))
    return {
        arm: {
            "questions": len(rows),
            "annotated": sum(x is not None for _, x, _ in rows),
            "median_nearest_s": float(np.median([d for d, _, _ in rows])),
            "stored": sum(bool(x) for _, x, _ in rows),
            "shown": sum(bool(y) for _, _, y in rows),
        }
        for arm, rows in stats.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    values = audit(a.root)
    write(a.root / "clock_audit.json", values)
    print(values)
