"""Combine disjoint cohorts only after all eight-slot runs have finished."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import difference
from script.prepare_early_memory import ARMS, read, replay, write


def collect(d):
    plan = read(d / "protocol.json")
    assert plan["method"] == "early-memory-v1" and read(d / "report.json")["complete"]
    ids = read(d / "pilot.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (d / "meta/data.jsonl").read_text().splitlines())
    }
    cases = read(d / "cases.json")
    selections = replay(max(len(c["times"]) for c in cases.values()))
    hits = []
    for i in ids:
        correct = np.ones(len(ARMS), dtype=bool)
        for b in "AB":
            uid = i + "_" + b
            row = read(d / "shards/s0" / f"{uid}.json")
            old = read(Path(plan["source"]) / "shards/s0" / f"{uid}.json")
            c = cases[uid]
            assert selections[len(c["times"])] == c["arms"] == c["clock"]
            for k in ["first8", "spread16"]:
                assert np.allclose(old[k]["raw"], row[k]["raw"], atol=0.05, rtol=0)
                assert np.argmax(old[k]["raw"]) == np.argmax(row[k]["raw"])
            for k in ARMS:
                assert row[k]["image_tokens"] == (1344 if k == "spread16" else 672)
            correct &= [
                "ABCDEF"[np.argmax(row[k]["raw"])] == labels[i]["answer_" + b.lower()]
                for k in ARMS
            ]
        hits.append(correct)
    return ids, np.array(hits, dtype=int)


def combine(root):
    left, x = collect(root / "dev")
    right, y = collect(root / "replica")
    assert not set(left) & set(right) and (len(left), len(right)) == (120, 89)
    rng = np.random.default_rng(1213)
    draws = np.concatenate(
        [
            rng.integers(120, size=(20000, 120)),
            rng.integers(120, 209, size=(20000, 89)),
        ],
        axis=1,
    )
    rows = np.concatenate([x, y])
    first, full, sp, dem = rows.T
    result = {
        "counts": dict(zip(ARMS, rows.sum(axis=0).tolist())),
        "demand8_vs_spread8": difference(dem - sp, draws),
        "first8_vs_demand8": difference(first - dem, draws),
        "first8_vs_spread8": difference(first - sp, draws),
        "demand8_vs_spread16": difference(dem - full, draws),
    }
    write(root / "analysis.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    combine(p.parse_args().root)
