"""Capacity of the pending queue versus calls made by the vision encoder."""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_recent_defer import MODES, read, reader, replay, schedule, write

CAPS = (4, 8, 12, 16, 24, 32, 40, 192)


def measure(job):
    root, src, k, w, drops = job
    c = read(src / f"gpu-{w}/cases.json")[k]
    stops = {v["start"] + d for v in c["asks"].values() for d in (0, 570)} | {c["n"]}
    sizes = read(root / (k + ".json"))["sizes"]
    history = read(root / "simulation.json")["results"][str(w)]["videos"][k]["modes"]
    result = {}
    for m in MODES:
        for cap in CAPS if m != "immediate" else [192]:
            rec = replay(sizes, w, stops, drops, m, cap)
            if cap == 192:
                assert rec == history[m]
            result[f"{m}_{cap}"] = rec
    return k, result


def run(root, src):
    hashes = read(root / "lengths.json")
    assert all(reader.sha(root / (k + ".json")) == v for k, v in hashes.items())
    output = {}
    for w in (8, 32):
        drops = schedule(
            max(len(read(root / (k + ".json"))["sizes"]) for k in hashes), w
        )
        with ProcessPoolExecutor(4) as pool:
            d = dict(pool.map(measure, [(root, src, k, w, drops) for k in hashes]))
        stats = {}
        for tag in next(iter(d.values())):
            rows = [r[tag] for r in d.values()]
            x = sum((Counter(r["totals"]) for r in rows), Counter())
            q = [j for r in rows for j in r["query_batches"]]
            stats[tag] = {
                **x,
                "peak": max(r["peak"] for r in rows),
                "pending": max(r["backlog"] for r in rows),
                "p95": int(np.quantile(q, 0.95, method="higher")),
                "max": max(q),
            }
        for cap in CAPS:
            print(
                w,
                cap,
                [
                    (m, stats[f"{m}_{cap}"]["inputs"], stats[f"{m}_{cap}"]["max"])
                    for m in MODES[1:]
                ],
                flush=True,
            )
        output[str(w)] = {"stats": stats, "rows": d}
    write(root / "caps.json", {"at": reader.now(), "results": output})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.src.resolve())
