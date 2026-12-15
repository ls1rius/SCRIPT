"""Exploratory 2x2 effects with the TwinPast pair as sampling unit."""

import json
import sys
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def evaluate(root):
    ids = read(root / "pilot.json")
    pred = read(root / "predictions.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    source = Path(read(root / "protocol.json")["source"])
    assert read(root / "report.json")["complete"]
    arms = ["spread16", "swap_halves", "within", "reverse"]
    values = []
    for uid in ids:
        ok = []
        for b in "AB":
            key = uid + "_" + b
            base = read(source / "shards/s0" / f"{key}.json")
            actual = read(root / "shards/s0" / f"{key}.json")
            for arm in ["spread16", "reverse"]:
                assert np.allclose(
                    base[arm]["raw"], actual[arm]["raw"], rtol=0, atol=0.05
                )
            ok.append(
                [pred[key][arm] == labels[uid]["answer_" + b.lower()] for arm in arms]
            )
        values.append(np.logical_and(*ok))
    x = np.array(values, dtype=float)
    assert x.shape == (len(ids), 4)
    # Effect signs are original orientation minus manipulated orientation.
    effects = {
        "half_position": np.array([1, -1, 1, -1]) / 2,
        "internal_order": np.array([1, 1, -1, -1]) / 2,
        "interaction": np.array([1, -1, -1, 1]),
        "swap_minus_within": np.array([0, 1, -1, 0]),
    }
    sample = np.random.default_rng(1213).integers(len(ids), size=(20000, len(ids)))
    result = {}
    for name, weights in effects.items():
        delta = x @ weights
        result[name] = {
            "pp": delta.mean() * 100,
            "bootstrap_95pp": np.quantile(
                delta[sample].mean(axis=1) * 100, [0.025, 0.975]
            ).tolist(),
        }
    return {
        "n": len(ids),
        "scores": dict(zip(arms, x.sum(axis=0).tolist())),
        "effects": result,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
