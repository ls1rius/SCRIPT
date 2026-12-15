"""Descriptive changes conditional on which presented image lists overlap annotations."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_evicted_qa import read, write, reader, DESIGN
from script.report_mid_ties import inference


def run(root):
    cfg = read(root / "design.json")
    assert (
        reader.sha(root / "design.json") == DESIGN
        and read(root / "report.json")["complete"]
    )
    audit = read(root / "independent.json")
    assert audit["verified"]
    eq = ROOT / read(ROOT / cfg["source"] / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    buckets = {}
    for r in read(ROOT / cfg["history"] / "nearest.json")["rows"]:
        u = r["uid"]
        views = read(root / "7b/shards/s0" / (u + ".json"))

        def accuracy(a):
            x = np.array(views[a]["original"])
            return int(x[gold[u]] == max(x)) * (24 // int((x == max(x)).sum()))

        group = str(r["nearest"]) + str(r["K"])
        buckets.setdefault(group, []).append((r["key"], accuracy("N"), accuracy("K")))
    stats = {}
    for group, rows in buckets.items():
        keys, n, k = zip(*rows)
        test = inference(keys, np.subtract(n, k))
        stats[group] = dict(
            n=len(keys),
            videos=len(set(keys)),
            N=sum(n) / 24,
            K=sum(k) / 24,
            delta=(sum(n) - sum(k)) / 24,
            p=test["p"],
            ci=[v / 24 for v in test["ci"]],
        )
        assert (
            abs(
                stats[group]["delta"]
                - audit["by_hit_main_then_control"]["K"][group]["net"]
            )
            < 1e-8
        )
    print(stats)
    write(root / "alignment.json", dict(exploratory=True, order="N,K", groups=stats))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
