"""Exact packet-size simulation and a relaxation of the forced encoding count."""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_recent_video import read, reader, write
from script_core.clock_query import target
from script_core.pooled_key8 import BASE, LIMIT
from script_core.recent_defer import promoted, select
from script_core.recent_key8 import RecentKey8

MODES = ("immediate", "oldest", "newest", "largest", "longest")


def schedule(n, w):
    writer = RecentKey8(w)
    prev = set()
    drops = []
    for t in range(1, n + 1):
        cur = set(writer.sites(t))
        assert cur - prev == {t - 1}
        drops.append(next(iter(prev - cur), None))
        prev = cur
    return drops


def replay(sizes, w, stops, drops, mode, cap=192, chooser=None):
    pending = {}
    live = {}
    total = BASE
    read_batches = []
    counts = Counter()
    peak = backlog = 0
    for j, (raw, compact) in enumerate(sizes):
        drop = drops[j]
        if drop is not None:
            total -= live.pop(drop)
            if drop in pending:
                del pending[drop]
                counts["skipped"] += 1
        pending[j] = (raw, promoted(j, w) if mode == "longest" else False)
        live[j] = raw
        total += raw
        while (
            total > LIMIT
            or len(pending) > cap
            or (mode == "immediate" and len(pending) == 4)
        ):
            group = (
                chooser(pending, j, w)
                if chooser is not None
                else (list(pending) if mode == "immediate" else select(pending, mode))
            )
            assert 0 < len(group) <= 4
            counts["write_batches"] += 1
            counts["encoded"] += len(group)
            for k in group:
                del pending[k]
                total += sizes[k][1] - live[k]
                live[k] = sizes[k][1]
        peak = max(peak, total)
        backlog = max(backlog, len(pending))
        if j + 1 in stops:
            batches = (len(pending) + 3) // 4
            read_batches.append(batches)
            counts["read_batches"] += batches
            counts["encoded"] += len(pending)
            for k in pending:
                total += sizes[k][1] - live[k]
                live[k] = sizes[k][1]
            pending.clear()
            assert total == BASE + sum(live.values()) <= LIMIT
            peak = max(peak, total)
    assert not pending and counts["skipped"] + counts["encoded"] == len(sizes)
    counts["inputs"] = 4 * (counts["read_batches"] + counts["write_batches"])
    return {
        "totals": dict(counts),
        "peak": peak,
        "backlog": backlog,
        "query_batches": read_batches,
    }


def interval_bound(intervals, caps):
    """Drop the latest-finishing active interval when a capacity is exceeded."""
    active = {}
    rejected = 0
    for t, cap in enumerate(caps):
        active = {j: end for j, end in active.items() if end > t}
        if t in intervals:
            active[t] = intervals[t]
        while len(active) > cap:
            del active[max(active, key=active.get)]
            rejected += 1
    return len(intervals) - rejected


def relax(sizes, w, stops, drops):
    # Any saved encoding must remain as raw bytes for the entire residence.
    # Relax to the cheapest representation for all other slots, then fit as many
    # eligible raw packets as possible per prefix. Disjoint phases tighten the bound.
    n = len(sizes)
    last = [n] * n
    for t, j in enumerate(drops[:n]):
        if j is not None:
            last[j] = t
    next_stop = n
    may = set()
    for j in reversed(range(n)):
        if j + 1 in stops:
            next_stop = j + 1
        if last[j] < next_stop:
            assert last[j] - j >= w
            may.add(j)
    capacity = BASE
    active = {}
    phase = [0] * w
    span = 0
    caps = []
    for j, (raw, keyed) in enumerate(sizes):
        drop = drops[j]
        if drop is not None:
            capacity -= min(sizes[drop])
            active.pop(drop, None)
        capacity += min(raw, keyed)
        if j in may:
            active[j] = max(0, raw - keyed)
        room = LIMIT - capacity
        kept = 0
        for extra in sorted(active.values()):
            if extra > room:
                break
            kept += 1
            room -= extra
        caps.append(kept)
        span += kept
        phase[j % w] += kept
    packing = interval_bound({j: last[j] for j in may}, caps)
    bound = min(packing, len(may), span // w, min(phase))
    # For any fixed phase, each skipped packet is present at least once.
    return {
        "eligible": len(may),
        "phase": min(phase),
        "packing": packing,
        "max_skips": bound,
        "min_encoded": n - bound,
    }


def analyze(job):
    out, k, w, stops, drops = job
    sizes = read(out / (k + ".json"))["sizes"]
    bound = relax(sizes, w, stops, drops)
    results = {m: replay(sizes, w, stops, drops, m) for m in MODES}
    assert all(x["totals"]["encoded"] >= bound["min_encoded"] for x in results.values())
    return k, bound, results


def run(out, src):
    hashes = read(out / "lengths.json")
    cases = read(src / "cases.json")
    stops = {}
    for k, h in hashes.items():
        assert reader.sha(out / (k + ".json")) == h
        case = cases[k]
        stops[k] = {
            n + d
            for u, n in case["early"].items()
            if target(case["stems"][u]) is None
            for d in (0, 570)
        } | {case["n"]}
        assert len(read(out / (k + ".json"))["sizes"]) == case["n"]
    assert len(stops) == 12
    results = {}
    for w in (8, 32):
        drops = schedule(max(cases[k]["n"] for k in hashes), w)
        with ProcessPoolExecutor(4) as pool:
            data = list(
                pool.map(analyze, [(out, k, w, stops[k], drops) for k in hashes])
            )
        bound = sum((Counter(b) for _, b, _ in data), Counter())
        stats = {}
        for mode in MODES:
            rows = [s[mode] for _, _, s in data]
            counts = sum((Counter(r["totals"]) for r in rows), Counter())
            q = [n for r in rows for n in r["query_batches"]]
            stats[mode] = {
                **counts,
                "peak": max(r["peak"] for r in rows),
                "pending": max(r["backlog"] for r in rows),
                "queries": len(q),
                "p95": int(np.quantile(q, 0.95, method="higher")),
                "max": max(q),
            }
            print(w, mode, stats[mode], flush=True)
        results[str(w)] = {
            "summary": stats,
            "bound": dict(bound),
            "videos": {k: {"bounds": b, "modes": s} for k, b, s in data},
        }
        print(w, bound, flush=True)
    write(
        out / "simulation.json",
        {"at": reader.now(), "src": str(src), "results": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.src.resolve())
