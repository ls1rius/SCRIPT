"""Paired manipulation checks. Opposite-branch labels never enter inference."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def read(path):
    return json.loads(path.read_text())


def analyze(root):
    meta = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    plan = read(root / "protocol.json")
    groups = defaultdict(list)
    for uid in read(root / "pilot.json"):
        files = [root / "shards/s0" / f"{uid}_{b}.json" for b in "AB"]
        if not all(p.exists() for p in files):
            continue
        pair = meta[uid]
        a, b = ["ABCDEF".index(pair[f"answer_{k}"]) for k in "ab"]
        assert a != b
        rows = [read(p) for p in files]
        rec = {}
        for arm in plan["arms"]:
            x, y = [np.array(r[arm]["raw"]) for r in rows]
            pred = (int(x.argmax()), int(y.argmax()))
            rec[arm] = (
                pred == (a, b),
                pred == (b, a),
                pred[0] == pred[1],
                float(x[a] - x[b] - y[a] + y[b]),
            )
        for g in ("all", pair["task"], f"options_{len(pair['options'])}"):
            groups[g].append(rec)
    result = {}
    for g, records in groups.items():
        metrics = {}
        for arm in plan["arms"]:
            d = [r[arm] for r in records]
            gains = sum(r["spread16"][0] and not r[arm][0] for r in records)
            losses = sum(r[arm][0] and not r["spread16"][0] for r in records)
            metrics[arm] = {
                "correct": sum(i[0] for i in d),
                "inverted": sum(i[1] for i in d),
                "same": sum(i[2] for i in d),
                "oriented": sum(i[3] > 0.001 for i in d),
                "negative": sum(i[3] < -0.001 for i in d),
                "toward_original": gains,
                "away_from_original": losses,
                "p": binomtest(gains, gains + losses).pvalue if gains + losses else 1.0,
            }
        result[g] = {"n": len(records), "metrics": metrics}
    return {"complete": len(groups["all"]) == plan["pairs"], "groups": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(a.root), indent=2))
