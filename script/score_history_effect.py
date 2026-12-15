"""Offline use of opposite-branch labels for diagnosis only. Never an inference rule."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np


def score(root):
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    ids = json.loads((root / "pilot.json").read_text())
    arms = json.loads((root / "protocol.json").read_text())["arms"]
    margins = {arm: {"all": [], "same": []} for arm in arms}
    for uid in ids:
        a, b = ["ABCDEF".index(labels[uid][f"answer_{letter}"]) for letter in "ab"]
        assert a != b
        rows = [
            json.loads((root / "shards/s0" / f"{uid}_{k}.json").read_text())
            for k in "AB"
        ]
        for arm in arms:
            x, y = [np.asarray(r[arm]["raw"]) for r in rows]
            margin = float((x[a] - x[b]) - (y[a] - y[b]))
            margins[arm]["all"].append(margin)
            if x.argmax() == y.argmax():
                margins[arm]["same"].append(margin)
    return {
        arm: {
            k: {
                "n": len(v),
                "positive": sum(d > 0.001 for d in v),
                "negative": sum(d < -0.001 for d in v),
                "median": median(v) if v else None,
            }
            for k, v in g.items()
        }
        for arm, g in margins.items()
    }


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
