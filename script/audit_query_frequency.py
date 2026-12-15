"""Replay exact byte lengths with exogenous periodic and geometric query arrivals."""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_deferred_transfer import (
    CAPS,
    DESIGN,
    predict,
    read,
    reader,
    schedule,
    write,
)
from script.run_recent_defer import DESIGN as FIRST

SPACING = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def schedules(n, index):
    assert n >= 192
    yield "end", {n}
    for gap in SPACING:
        yield f"regular_{gap}", set(range(192, n + 1, gap)) | {n}
        rand = np.random.default_rng([1213, index, gap])
        times = 192 + np.cumsum(rand.geometric(1 / gap, size=n - 192))
        yield f"random_{gap}", set(map(int, times[times <= n])) | {192, n}


def analyze(job):
    base, key, i, drops = job
    sizes = read(base / (key + ".json"))["sizes"]
    data = {}
    for name, stops in schedules(len(sizes), i):
        pair = {}
        for w in CAPS:
            r = predict(sizes, w, stops, drops[w])
            if w == 8:
                pair["direct"] = r["immediate"]
            else:
                assert (
                    pair["direct"]["totals"]["inputs"]
                    == r["immediate"]["totals"]["inputs"]
                )
            pair[str(w)] = r["deferred"]
            if name == "regular_1" or name == "random_1":
                assert pair[str(w)]["totals"]["skipped"] == 0
        for r in pair.values():
            assert len(stops) == len(r["query_batches"])
            r["histogram"] = dict(Counter(r.pop("query_batches")))
        data[name] = pair
    return key, data


def aggregate(items):
    h = sum((Counter(x["histogram"]) for x in items), Counter())
    totals = sum((Counter(x["totals"]) for x in items), Counter())
    a = np.repeat(list(h.keys()), list(h.values()))
    return {
        **totals,
        "queries": len(a),
        "max": int(max(a)),
        "median": float(np.median(a)),
        "peak": max(x["peak"] for x in items),
        "p95": int(np.quantile(a, 0.95, method="higher")),
    }


def run(base, out):
    assert reader.sha(out / "design.json") == DESIGN
    d = reader.sha(base / "design.json")
    assert d in (FIRST, DESIGN)
    raw = read(base / "lengths.json")
    lengths = []
    for k, h in raw.items():
        f = base / (k + ".json")
        assert reader.sha(f) == h
        lengths.append(len(read(f)["sizes"]))
    assert (len(lengths), sum(lengths)) == ((12, 54198) if d == FIRST else (28, 88214))
    drops = {w: schedule(max(lengths), w) for w in CAPS}
    with ProcessPoolExecutor(4) as pool:
        records = dict(
            pool.map(analyze, [(base, k, i, drops) for i, k in enumerate(sorted(raw))])
        )
    table = {}
    for name, _ in schedules(192, 0):
        row = {
            m: aggregate([v[name][m] for v in records.values()])
            for m in ["direct", "8", "32"]
        }
        table[name] = row
        cost = row["direct"]["inputs"]
        print(
            name,
            row["direct"]["queries"],
            cost,
            [
                (
                    v["inputs"],
                    round(100 * (1 - v["inputs"] / cost), 2),
                    v["median"],
                    v["max"],
                )
                for v in [row["8"], row["32"]]
            ],
            flush=True,
        )
    write(
        out / f"frequency-{len(raw)}.json",
        {
            "at": reader.now(),
            "base": str(base),
            "hashes": raw,
            "totals": table,
            "videos": records,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.base.resolve(), a.out.resolve())
