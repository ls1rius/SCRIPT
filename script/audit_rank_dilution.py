"""Account for exact reference hits gained and lost when a nested visual bank grows.

Counts are descriptive. Frames added by a larger bank can displace a high-ranked
old observation. Nothing about the visual readout is inferred from rank alone.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.run_online_pilot import read, reader, write
from script_core.capacity_curve import subgrids
from script_core.clock_query import target

BUDGETS = [16, 64, 192]
READS = [1, 2, 4, 8, 16]


def ranks(n, times, values, bounds):
    import math

    if (
        len(values) != 192
        or len(times) != 192
        or sorted(set(times)) != times
        or not all(math.isfinite(v) for v in values)
    ):
        raise ValueError("alignment")
    pools = subgrids(n)
    lo, hi = bounds
    before = set()
    rank = {}
    for k in BUDGETS:
        pool = pools[f"k{k}"]
        if not before <= set(pool):
            raise ValueError("not nested")
        before = set(pool)
        order = sorted(pool, key=lambda j: (-values[j], j))
        rank[k] = next(
            (i + 1 for i, j in enumerate(order) if lo <= times[j] < hi), None
        )
    return rank


def transition(a, b, slots):
    if a is not None and b is None:
        raise ValueError("nested store lost a retained hit")
    if b is None:
        return "absent"
    if a is None:
        return "new_read" if b <= slots else "new_unread"
    if a <= slots:
        return "maintained" if b <= slots else "displaced"
    return "rescued" if b <= slots else "both_unread"


def summarize(rows):
    from collections import Counter

    hits = {
        k: {
            r: sum(row["rank"][k] is not None and row["rank"][k] <= r for row in rows)
            for r in READS
        }
        for k in BUDGETS
    }
    stored = {k: sum(row["rank"][k] is not None for row in rows) for k in BUDGETS}
    changes = {}
    for small, large in [(16, 64), (64, 192), (16, 192)]:
        counts = Counter(
            transition(row["rank"][small], row["rank"][large], 16) for row in rows
        )
        assert (
            counts["new_read"] + counts["new_unread"] == stored[large] - stored[small]
        )
        assert (
            counts["new_read"] + counts["rescued"] - counts["displaced"]
            == hits[large][16] - hits[small][16]
        )
        changes[f"{small}_to_{large}"] = dict(counts)
    return {
        "n": len(rows),
        "videos": len({r["key"] for r in rows}),
        "stored": stored,
        "hits": hits,
        "changes": changes,
    }


def audit(roots):
    rows = []
    used = set()
    for root in roots:
        if not read(root / "report.json")["complete"]:
            raise ValueError("incomplete")
        gold = read(root / "evaluation.json")
        frozen = read(root / "frozen_hashes.json")
        for name in ["queries.json", "evaluation.json"]:
            assert reader.sha(root / name) == frozen[name]
        source = root / "shards/s0"
        for key, qs in read(root / "queries.json").items():
            if key in used:
                raise ValueError("repeated video")
            used.add(key)
            for name in ["compressed.bin", "metadata.json"]:
                path = f"states/{key}/{name}"
                assert reader.sha(root / path) == frozen[path]
            state = root / "states" / key
            n = read(state / "metadata.json")["samples"]
            times = bank(state / "compressed.bin")
            sim = read(source / f"{key}.retrieval.json")
            assert sim["uids"] == list(qs) and len(sim["scores"]) == len(qs)
            for uid, values in zip(qs, sim["scores"]):
                bounds = gold[uid]["bounds"]
                if not bounds or bounds[1] - bounds[0] > 60:
                    continue
                rank = ranks(n, times, values, bounds)
                selected = read(source / f"{uid}.json")["top"]["times"]
                expected = [
                    times[j]
                    for j in sorted(
                        sorted(range(192), key=lambda j: (-values[j], j))[:16]
                    )
                ]
                assert selected == expected
                rows.append(
                    {
                        "key": key,
                        "uid": uid,
                        "rank": rank,
                        "cue": target(qs[uid]["query"]) is not None,
                    }
                )
    return {
        "at": reader.now(),
        "batches": [r.name for r in roots],
        "all": summarize(rows),
        "cued": summarize([r for r in rows if r["cue"]]),
        "uncued": summarize([r for r in rows if not r["cue"]]),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--part", choices=["dev", "test"], required=True)
    args = p.parse_args()
    roots = sorted(x.parent for x in (args.series / "qa").glob("batch-*/report.json"))
    if args.part == "dev":
        roots = roots[:4]
        assert [r.name for r in roots] == [f"batch-{i:03d}" for i in range(1, 5)]
    else:
        assert read(args.series / "long_status.json")["status"] == "complete"
        roots = roots[4:]
        assert sum(read(r / "protocol.json")["questions"] for r in roots) == 1274
    result = audit(roots)
    write(args.out, result)
    for g in ["all", "cued", "uncued"]:
        print(
            g,
            result[g]["n"],
            result[g]["stored"],
            result[g]["hits"],
            result[g]["changes"]["64_to_192"],
        )
