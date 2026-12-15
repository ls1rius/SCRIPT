"""Compare all 28 fixed positions with change, with a family correction."""

from pathlib import Path
import sys
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_repeat import read, write, reader
from script.report_mid_ties import exact_flip


def run(root):
    data = read(root / "ranks.json")
    assert reader.sha(root / "ranks-design.json") == data["design"]
    results = {}
    for task in ("HSR", "EOR"):
        rows = [r for r in data["rows"] if r["task"] == task]
        tests = []
        for j, rank in enumerate(data["ranks"]):
            diff = Counter()
            gain = loss = 0
            for r in rows:
                value = r["Pfull"] - int(all(h[j] for h in r["hit"]))
                diff[r["stem"]] += value
                gain += int(value > 0)
                loss += int(value < 0)
            assert (
                data["stats"][task]["change"] - sum(diff.values())
                == data["stats"][task]["fixed"][j]
            )
            p = exact_flip(list(diff.values()))
            tests.append(
                dict(rank=rank, gain=gain, loss=loss, p=p, bonferroni=min(1.0, p * 56))
            )
        results[task] = tests
        print(
            task,
            max(tests, key=lambda r: r["p"]),
            sum(t["bonferroni"] < 0.05 and t["gain"] > t["loss"] for t in tests),
        )
    write(
        root / "family.json", dict(sha=reader.sha(root / "ranks.json"), tests=results)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
