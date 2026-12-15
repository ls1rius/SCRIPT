"""Counterfactual stream audit of a causal histogram detector; harness holds full input."""

import argparse
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.calibrate_cuts import extract
from script.run_online_pilot import read, reader, write
from script_core.causal_cuts import MAX_BYTES, K, distances, segments
from script_core.long_memory import CAPACITY
from script_core.online_retention import hit, spread


@lru_cache(maxsize=32768)
def within(n, k):
    return tuple(spread(n, k))


def select(sizes):
    base, rest = divmod(K, len(sizes))
    t = 0
    sites = set()
    for i, n in enumerate(sizes):
        sites.update(t + j for j in within(n, base + (i < rest)))
        t += n
    assert len(sites) <= K
    return sites


def compare(a, b, offset, times, spans, different):
    common = {i for i in different if offset + i in a and offset + i in b}

    def cover(values, branch):
        return hit([times[i] for i in values], spans[branch])

    return {
        "timelines_differ": int(a != b),
        "any_common_change": int(bool(common)),
        "common_coverage": int(all(cover(common, s) for s in "AB")),
        "own_coverage": int(
            all(
                cover((i for i in different if offset + i in bank), s)
                for s, bank in zip("AB", (a, b))
            )
        ),
        "slots_A": len(a),
        "slots_B": len(b),
    }


def replay(ids, hist, meta, cases, different, threshold):
    # Reuse only adjacent-frame scores, with the two joins explicitly recomputed.
    internal = {}
    n = {}
    for uid in ids:
        for side in "AB":
            h = hist[uid + "_" + side]
            assert (
                len(h)
                == len(cases[uid + "_A"]["times"])
                == len(cases[uid + "_B"]["times"])
            )
            n[uid] = len(h)
            internal[uid + side] = np.flatnonzero(
                distances(h[:-1], h[1:]) >= threshold
            ).tolist()
    joins = {}
    for i, uid in enumerate(ids):
        prev = ids[i - 1]
        for left, right in ["AA", "AB", "BA"]:
            joins[(uid, left, right)] = (
                distances(hist[prev + "_" + left][-1], hist[uid + "_" + right][0])
                >= threshold
            )

    total = sum(n.values())
    counts = {
        uid: {mode: Counter() for mode in ["detected", "reversed_lengths"]}
        for uid in ids
    }
    score = Counter()
    for shift in range(len(ids)):
        order = ids[shift:] + ids[:shift]
        starts = {}
        t = 0
        for uid in order:
            starts[uid] = t
            t += n[uid]

        def generate(target=None, starts=starts):
            prev = "A"
            candidates = []
            for uid, start in starts.items():
                side = "B" if uid == target else "A"
                if start and joins[(uid, prev, side)]:
                    candidates.append(start)
                candidates.extend(start + j + 1 for j in internal[uid + side])
                prev = side
            return segments(candidates, total)

        a = generate()
        cut = set(np.cumsum(a[:-1]).tolist())
        score.update(
            {
                "correct": len(cut & set(starts.values())),
                "detected": len(cut),
                "possible": len(ids) - 1,
                "at_cap": int(len(a) == K),
            }
        )
        fixed = [select(a), select(a[::-1])]
        for uid, start in starts.items():
            b = generate(uid)
            for j, mode in enumerate(["detected", "reversed_lengths"]):
                stats = compare(
                    fixed[j],
                    fixed[j] if a == b else select(b if j == 0 else b[::-1]),
                    start,
                    cases[uid + "_A"]["times"],
                    meta[uid]["evidence_intervals"],
                    different[uid],
                )
                counts[uid][mode].update(stats)
    mean = {
        m: {
            k: sum(d[m][k] for d in counts.values())
            / len(ids)
            / (len(ids) if k.startswith("slots") else 1)
            for k in counts[ids[0]][m]
        }
        for m in counts[ids[0]]
    }
    return {
        "threshold": threshold,
        "mean_counts": mean,
        "all_A_cut_totals": score,
        "counts_by_pair": counts,
    }


def run(args):
    root = args.root
    source = args.source.resolve()
    data = read(root / f"stream_{args.split}.json")
    if Path(data["source"]) != source or MAX_BYTES > CAPACITY:
        raise ValueError("mismatched source or storage cap")
    expected = 120 if args.split == "dev" else 89
    if args.split == "dev":
        ids = read(source / "pilot.json")
        with np.load(root / "calibration.npz", allow_pickle=False) as archive:
            hist = dict(archive)
    else:
        ids, hist = extract(source, root / "test_cuts.npz")
    assert len(ids) == expected
    digests = read(source / "frozen_hashes.json")
    for name in ["cases.json", "pilot.json", "meta/data.jsonl"]:
        assert reader.sha(source / name) == digests[name]
    meta = {
        x["pair_id"]: x
        for x in map(json.loads, (source / "meta/data.jsonl").read_text().splitlines())
    }
    cases = read(source / "cases.json")
    res = {
        "pairs": len(ids),
        "max_bytes": MAX_BYTES,
        "design_sha": reader.sha(root / "cuts_design.json"),
        "at": reader.now(),
    }
    for name, threshold in [("f1", 0.4), ("count", 0.55)]:
        item = replay(ids, hist, meta, cases, data["different_sites"], threshold)
        print(name, item["mean_counts"], item["all_A_cut_totals"], flush=True)
        res[name] = item
    write(root / f"cuts_{args.split}.json", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    run(p.parse_args())
