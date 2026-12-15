"""Exploratory CPU replay. No questions, annotations or sister branches during selection."""

import heapq
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.online_retention import IntervalWinners, hit, spread


def select(array, k=16):
    peaks = []
    local = IntervalWinners(k)
    shuffled = IntervalWinners(k)
    first = IntervalWinners(k)
    rng = random.Random(1213)
    previous = None
    for i, frame in enumerate(array):
        current = cv2.resize(frame, (64, 40), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        if previous is None:
            score = 0.0
        else:
            diff = np.abs(current - previous).mean(axis=-1)
            cells = diff.reshape(8, 5, 8, 8).mean(axis=(1, 3))
            score = float(
                np.partition(cells.ravel(), -4)[-4:].mean() - np.median(cells)
            )
        previous = current
        local.push(score)
        shuffled.push(rng.random())
        first.push(0.0)
        if len(peaks) < k:
            heapq.heappush(peaks, (score, -i))
        else:
            heapq.heappushpop(peaks, (score, -i))
    baseline = first.indices()
    assert baseline == spread(len(array), k)
    return {
        "first": baseline,
        "peak_global": sorted(-i for _, i in peaks),
        "peak_local": local.indices(),
        "random_local": shuffled.indices(),
    }


def run(root):
    cv2.setNumThreads(1)
    ids = json.loads((root / "pilot.json").read_text())
    cases = json.loads((root / "cases.json").read_text())
    chosen = {}
    for uid in cases:
        chosen[uid] = select(np.load(root / "frames" / f"{uid}.npy", mmap_mode="r"))
    (root / "bucket_indices.json").write_text(json.dumps(chosen, indent=2))
    rows = {
        x["pair_id"]: x
        for x in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    covered = {k: set() for k in next(iter(chosen.values()))}
    by_branch = {k: 0 for k in covered}
    for i in ids:
        for arm, good in covered.items():
            hits = []
            for b in "AB":
                uid = i + "_" + b
                times = [cases[uid]["times"][j] for j in chosen[uid][arm]]
                hits.append(hit(times, rows[i]["evidence_intervals"][b]))
            by_branch[arm] += sum(hits)
            if all(hits):
                good.add(i)
    base = covered["first"]
    summary = {
        k: {
            "pairs": len(v),
            "branches": by_branch[k],
            "gains": len(v - base),
            "losses": len(base - v),
        }
        for k, v in covered.items()
    }
    (root / "bucket_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
