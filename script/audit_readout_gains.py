"""Post-hoc decomposition of paired short-window gains. No causal mediation claim."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.report_long_memory import compare
from script.run_online_pilot import read, reader, write
from script_core.clock_query import target


def distance(times, bounds):
    lo, hi = bounds
    if any(lo <= t < hi for t in times):
        return 0.0
    # Distance to the nearest annotated integer-second bin, zero only on a hit.
    return min(max(lo - int(t), int(t) - hi + 1) for t in times)


def summarize(rows, a, b):
    group = [r for r in rows if a in r["ok"] and b in r["ok"]]

    def tab(data):
        return {
            "a": sum(r["ok"][a] for r in data),
            "b": sum(r["ok"][b] for r in data),
            "text": sum(r["ok"]["text"] for r in data),
            **compare(a, b, data),
        }

    all_rows = tab(group)
    breakdown = {}
    for tol in [0, 10, 30]:
        bins = defaultdict(list)
        for row in group:
            x, y = [row["distance"][arm] <= tol for arm in [a, b]]
            bins[
                {
                    (True, False): "a_only",
                    (False, True): "b_only",
                    (True, True): "both",
                    (False, False): "neither",
                }[x, y]
            ].append(row)
        breakdown[str(tol)] = {k: tab(v) for k, v in bins.items()}
        for m in ("n", "gains", "losses", "net"):
            assert sum(v[m] for v in breakdown[str(tol)].values()) == all_rows[m]
    return {
        "all": all_rows,
        "retrieved": breakdown,
        "cued": tab([r for r in group if r["cue"]]),
        "uncued": tab([r for r in group if not r["cue"]]),
    }


def run(series, direct_roots=()):
    scored = {}
    for d in direct_roots:
        assert read(d / "report.json")["complete"]
        for b in read(d / "protocol.json")["batches"]:
            assert b not in scored
            scored[b] = d
    rows = []
    vids = set()
    seen = set()
    used = []
    for report in sorted((series / "qa").glob("batch-*/report.json")):
        root = report.parent
        if direct_roots and root.name not in scored:
            continue
        assert read(report)["complete"]
        used.append(root.name)
        gold = read(root / "evaluation.json")
        for key, qs in read(root / "queries.json").items():
            assert key not in vids
            vids.add(key)
            for uid, q in qs.items():
                assert uid not in seen and gold[uid]["video"] == key
                seen.add(uid)
                bounds = gold[uid]["bounds"]
                if not bounds or bounds[1] - bounds[0] > 60:
                    continue
                inputs = read(root / "shards/s0" / f"{uid}.json")
                result = (
                    read(scored[root.name] / "shards/s0" / f"{uid}.json")
                    if scored
                    else inputs
                )
                assert all(
                    inputs[a]["times"] == item["times"] for a, item in result.items()
                )
                correct = {
                    a: "ABCD"[np.argmax(s["raw"])] == gold[uid]["answer"]
                    for a, s in result.items()
                }
                dist = {
                    a: distance(r["times"], bounds)
                    for a, r in result.items()
                    if a != "text"
                }
                rows.append(
                    {
                        "uid": uid,
                        "key": key,
                        "ok": correct,
                        "distance": dist,
                        "cue": target(q["query"]) is not None,
                    }
                )
    if scored and set(scored) != set(used):
        raise ValueError("missing batch")
    pairs = [
        ("top", "compressed"),
        ("strat", "compressed"),
        ("top", "strat"),
        ("ref16", "top"),
    ]
    if not scored:
        pairs.extend([("novel", "time"), ("nested", "strat")])
    return {
        "at": reader.now(),
        "direct": bool(scored),
        "batches": used,
        "videos": len(vids),
        "n": len(rows),
        "breakdown": {a + "__" + b: summarize(rows, a, b) for a, b in pairs},
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--direct", type=Path, nargs="+")
    a = p.parse_args()
    result = run(a.series, a.direct or ())
    write(a.out, result)
    for name, x in result["breakdown"].items():
        print(
            name,
            "net",
            x["all"]["net"],
            "cued",
            x["cued"]["net"],
            "neither",
            [
                (tol, v.get("neither", {}).get("net", 0))
                for tol, v in x["retrieved"].items()
            ],
            "exact",
            {
                k: (row["n"], row["gains"], row["losses"])
                for k, row in x["retrieved"]["0"].items()
            },
        )
