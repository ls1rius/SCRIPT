"""Per-query integer certificates for distinct and padded encoder input counts."""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_query_frequency import schedules
from script.bound_recent_defer import instances, verify, work
from script.run_deferred_transfer import (
    CAPS,
    PHASES,
    predict,
    read,
    reader,
    schedule,
    write,
)


def check_intervals(sizes, drops, stops, cap, proofs):
    total = Counter()
    for (rooms, items), p in zip(instances(sizes, drops, stops), proofs, strict=True):
        upper = verify(rooms, items, cap, p["prices"])
        assert upper == p["max_skip"] and upper <= len(items)
        count = len(rooms) - upper
        total.update(
            {
                "arrivals": len(rooms),
                "time_only_skip": len(items),
                "capacity_skip_bound": upper,
                "min_encoded": count,
                "min_inputs": 4 * ((count + 3) // 4),
            }
        )
    return total


def run(root, src, check):
    hashes = read(root / "lengths.json")
    plan = read(src / "plan.json")
    cases = {k: c for v in plan.values() for k, c in v["cases"].items()}
    assert set(cases) == set(hashes) and len(cases) == 28
    assert all(reader.sha(root / (k + ".json")) == h for k, h in hashes.items())
    freq = read(root / "frequency-28.json")
    ceil = read(root / "ceiling-28.json")
    reports = {}
    for w, cap in CAPS.items():
        drops = schedule(max(c["n"] for c in cases.values()), w)
        for name in ("event", "random_32"):
            stops = {}
            for i, k in enumerate(sorted(cases)):
                c = cases[k]
                if name == "event":
                    stops[k] = {
                        v["start"] + d for v in c["asks"].values() for _, d in PHASES
                    } | {c["n"]}
                else:
                    stops[k] = dict(schedules(c["n"], i))[name]
            path = root / f"dual-{name}-{w}.json"
            if not check:
                jobs = [(root, k, w, c["n"], stops[k], drops) for k, c in cases.items()]
                with ProcessPoolExecutor(3) as pool:
                    write(path, dict(pool.map(work, jobs)))
            dual = read(path)
            assert set(dual) == set(cases)
            rows = {}
            for k, c in cases.items():
                sizes = read(root / (k + ".json"))["sizes"]
                assert len(sizes) == c["n"]
                costs = check_intervals(sizes, drops, stops[k], cap, dual[k])
                counts = predict(sizes, w, stops[k], drops)["deferred"]["totals"]
                if name != "event":
                    assert counts == freq["videos"][k][name][str(w)]["totals"]
                assert (
                    counts["inputs"] >= costs["min_inputs"]
                    and counts["encoded"] >= costs["min_encoded"]
                )
                costs.update(counts)
                rows[k] = dict(costs)
            summed = dict(sum((Counter(v) for v in rows.values()), Counter()))
            assert summed["arrivals"] == 88214
            if name != "event":
                assert (
                    summed["time_only_skip"] == ceil["table"][str(w)][name]["possible"]
                )
            reports[name + "_" + str(w)] = {
                "proof": reader.sha(path),
                "totals": summed,
                "rows": rows,
            }
            print(name, w, summed, flush=True)
    write(root / "bounds.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.src.resolve(), a.check)
