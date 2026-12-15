"""Controlled history placement under shared context, reported separately from continuous video QA."""

import argparse
import io
import json
import struct
import sys
from bisect import bisect_left
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image

from script.run_online_pilot import read, reader, write
from script_core.episode_retention import slots
from script_core.long_memory import CAPACITY, SLOT, encode
from script_core.online_retention import hit


def pixel_diff(a, b):
    if np.array_equal(a, b):
        return False

    def jpeg(x):
        buf = encode(Image.fromarray(x), 0)
        return buf[8 : 8 + struct.unpack_from("<I", buf, 4)[0]]

    x, y = jpeg(a), jpeg(b)
    if x == y:
        return False
    return (
        Image.open(io.BytesIO(x)).convert("RGB").tobytes()
        != Image.open(io.BytesIO(y)).convert("RGB").tobytes()
    )


def differences(source, ids, cases):
    digests = read(source / "frozen_hashes.json")
    for rel in ("cases.json", "pilot.json", "meta/data.jsonl"):
        assert reader.sha(source / rel) == digests[rel]
    result = {}
    for uid in ids:
        a, b = [cases[uid + "_" + x] for x in "AB"]
        assert all(a[k] == b[k] for k in ["question", "options", "times"])
        pair = []
        for side in "AB":
            rel = f"frames/{uid}_{side}.npy"
            if reader.sha(source / rel) != digests[rel]:
                raise ValueError(rel)
            pair.append(np.load(source / rel, mmap_mode="r", allow_pickle=False))
        assert len(pair[0]) == len(pair[1]) == len(a["times"])
        result[uid] = [j for j, (x, y) in enumerate(zip(*pair)) if pixel_diff(x, y)]
    return result


def evaluate(ids, cases, meta, changed):
    k = 192
    total = sum(len(cases[i + "_A"]["times"]) for i in ids)
    # One uint32 for number of episodes plus per-episode counters and per-slot ordinal.
    max_segments = max(len(ids), (total + 159) // 160)
    limit = k * (SLOT + 4) + 4 + 4 * max_segments
    if limit > CAPACITY:
        raise ValueError("metadata budget")
    results = {i: {} for i in ids}
    sets = {i: set(changed[i]) for i in ids}
    for shift in range(len(ids)):
        order = ids[shift:] + ids[:shift]
        sizes = [len(cases[i + "_A"]["times"]) for i in order]
        start = 0
        policies = slots(sizes, k)
        assert all(0 < len(x) <= k and sorted(set(x)) == x for x in policies.values())
        for uid, n in zip(order, sizes):
            t = cases[uid + "_A"]["times"]
            spans = meta[uid]["evidence_intervals"]
            for arm, all_sites in policies.items():
                pos = [
                    j - start
                    for j in all_sites[
                        bisect_left(all_sites, start) : bisect_left(
                            all_sites, start + n
                        )
                    ]
                ]
                diff = [j for j in pos if j in sets[uid]]
                counts = results[uid].setdefault(
                    arm,
                    {"any_change": 0, "covered": 0, "changed_coverage": 0, "slots": 0},
                )
                counts["slots"] += len(pos)
                counts["any_change"] += int(bool(diff))
                counts["covered"] += all(
                    hit([t[j] for j in pos], spans[b]) for b in "AB"
                )
                counts["changed_coverage"] += all(
                    hit([t[j] for j in diff], spans[b]) for b in "AB"
                )
            start += n
    means = {
        arm: {
            metric: sum(row[arm][metric] for row in results.values()) / len(ids)
            for metric in results[ids[0]][arm]
        }
        for arm in policies
    }
    return {
        "at": reader.now(),
        "pairs": len(ids),
        "seconds": total / 4,
        "rotations": len(ids),
        "max_serialized_bytes": limit,
        "mean_counts": means,
        "counts_by_pair": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = args.source.resolve()
    ids = read(src / "pilot.json")
    cases = read(src / "cases.json")
    rows = {
        r["pair_id"]: r
        for r in map(json.loads, (src / "meta/data.jsonl").read_text().splitlines())
    }
    delta = differences(src, ids, cases)
    result = evaluate(ids, cases, rows, delta)
    result.update(source=str(src), different_sites=delta)
    write(args.out, result)
    print(result["pairs"], result["seconds"], result["mean_counts"])
