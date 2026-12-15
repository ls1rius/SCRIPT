"""Exact input collisions and an analytic shared-context delay stress test."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.run_online_pilot import read, write
from script_core.online_retention import spread


def placement_rate(changed, n, total, k):
    """Enumerate all legal starts, with identical preceding and following input.
    A distinction survives iff a retained site equals start + a changed offset."""
    if total < n:
        raise ValueError("too short")
    starts = np.zeros(total - n + 1, dtype=bool)
    offsets = np.flatnonzero(changed)
    for slot in spread(total, k):
        possible = slot - offsets
        starts[possible[(possible >= 0) & (possible < len(starts))]] = True
    return float(starts.mean())


def audit(root):
    c = read(root / "cases.json")
    ids = read(root / "pilot.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    result = {}
    for uid in ids:
        a, b = [c[uid + "_" + side] for side in "AB"]
        assert all(
            a[k] == b[k] for k in ("times", "arms", "clock", "question", "options")
        )
        assert labels[uid]["answer_a"] != labels[uid]["answer_b"]
        x, y = [
            np.load(
                root / "frames" / f"{uid}_{side}.npy", mmap_mode="r", allow_pickle=False
            )
            for side in "AB"
        ]
        assert len(x) == len(y) == len(a["times"])
        changed = np.array([not np.array_equal(i, j) for i, j in zip(x, y)])
        result[uid] = {
            "changed": np.flatnonzero(changed).tolist(),
            "samples": len(x),
            "exact_collision": {
                arm: not changed[idx].any().item() for arm, idx in a["arms"].items()
            },
            "placement_rate": {
                f"{m}min_k{k}": placement_rate(changed, len(x), m * 60 * 4, k)
                for m in [5, 30, 60]
                for k in [16, 64, 192, 512]
            },
        }
    first = next(iter(result.values()))
    return {
        "n": len(ids),
        "identical": {
            k: sum(r["exact_collision"][k] for r in result.values())
            for k in first["exact_collision"]
        },
        "mean_upper_bound": {
            k: float(np.mean([r["placement_rate"][k] for r in result.values()]))
            for k in first["placement_rate"]
        },
        "cases": result,
    }


def validate(root, data):
    results = read(root / "predictions.json")
    for uid, r in data["cases"].items():
        for arm, same in r["exact_collision"].items():
            if same:
                assert results[uid + "_A"][arm] == results[uid + "_B"][arm], uid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if not a.output.exists():
        write(a.output, audit(a.root))
    data = read(a.output)
    if (a.root / "predictions.json").exists():
        validate(a.root, data)
    print(data["identical"], data["mean_upper_bound"])
