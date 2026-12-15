"""Replay unknown stopping times. The final eight retained frames go to the reader."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_history_reader import hit, pilot, read, reader, write
from script_core.early_memory import advance, demand, peak, spread

ARMS = ["first8", "spread16", "spread8", "demand8"]


def replay(limit):
    prior = {k: set() for k in ARMS}
    out = {}
    for n in range(1, limit + 1):
        exact = set(demand(n))
        state = {
            "first8": exact,
            "spread16": set(spread(n, 16)),
            "spread8": set(spread(n, 8)),
            "demand8": set(advance(sorted(prior["demand8"]), n)),
        }
        for arm in ARMS:
            assert state[arm] <= prior[arm] | {n - 1}
            assert (
                len(state[arm])
                <= {"first8": 14, "spread16": 16, "spread8": 8, "demand8": 8}[arm]
            )
        prior = state
        slots = {k: sorted(v) for k, v in state.items()}
        slots["first8"] = slots["spread16"][:8]
        assert set(slots["first8"]) <= exact
        out[n] = slots
    return out


def prepare(source, out):
    if out.exists():
        raise ValueError(out)
    plan = read(source / "protocol.json")
    assert (
        plan["method"] == "history-local-order-v1"
        and not plan["large"]
        and read(source / "report.json")["complete"]
    )
    cases = read(source / "cases.json")
    hashes = read(source / "frozen_hashes.json")
    for rel in ["cases.json", "protocol.json", "pilot.json", "meta/data.jsonl"] + [
        f"frames/{uid}.npy" for uid in cases
    ]:
        assert reader.sha(source / rel) == hashes[rel]
    ids = read(source / "pilot.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (source / "meta/data.jsonl").read_text().splitlines())
    }
    counts = {u: len(c["times"]) for u, c in cases.items()}
    assert min(counts.values()) >= 16 and peak() == (14, 17)
    trace = replay(max(counts.values()))
    stats = {}
    for uid, c in cases.items():
        p, b = uid.rsplit("_", 1)
        arms = trace[counts[uid]]
        old = read(source / "shards/s0" / f"{uid}.json")
        for k in ("first8", "spread16"):
            assert c["arms"][k] == arms[k] == c["clock"][k]
        c.update(
            arms=arms, clock=arms, archived={k: old[k] for k in ("first8", "spread16")}
        )
        stats[uid] = {
            k: hit([c["times"][j] for j in idx], labels[p]["evidence_intervals"][b])
            for k, idx in arms.items()
        }
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    for rel in ["pilot.json", "meta/data.jsonl"]:
        shutil.copyfile(source / rel, out / rel)
    write(out / "cases.json", cases)
    coverage = {
        "by_branch": stats,
        "pair_total": {
            k: sum(all(stats[i + "_" + b][k] for b in "AB") for i in ids) for k in ARMS
        },
        "mean_shared_with_first8": {
            k: float(
                np.mean(
                    [
                        len(set(c["arms"][k]) & set(c["arms"]["first8"]))
                        for c in cases.values()
                    ]
                )
            )
            for k in ARMS
        },
        "prefixes_checked": len(trace),
    }
    write(out / "coverage.json", coverage)
    protocol = {
        "method": "early-memory-v1",
        "at": reader.now(),
        "model": plan["model"],
        "large": False,
        "compare_anchor": True,
        "pairs": plan["pairs"],
        "source": str(source),
        "arms": ARMS,
        "primary": [["demand8", "spread8"]],
        "secondary": [
            ["first8", "demand8"],
            ["first8", "spread8"],
            ["demand8", "spread16"],
        ],
        "notes": "Exploratory on the same 120 + 89 pairs, selected after finding that early history mattered. Primary pooled pair accuracy, two-sided exact test, positive if net > 0 and p < .05. demand8 greedily ranks only present images and the arrival by conditional use probability in the first eight of spread16 at an unknown stop. Fixed prior survival 1/m. spread8 uses the full timeline. Both have eight retained RGB frames and eight read, no query before write. first8 can be emulated exactly with 14 image slots. Excludes timestamps, index metadata and workspace.",
    }
    pilot.freeze(out, arms=ARMS, protocol=protocol)
    print({k: v for k, v in coverage.items() if k != "by_branch"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path)
    a = p.parse_args()
    prepare(a.source.resolve(), a.out.resolve())
