"""Secondary CPU check: prioritize bytes saved times remaining guaranteed lifetime."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_recent_defer import read, reader, replay, schedule, write
from script.run_recent_defer import CAPS
from script_core.equal_bytes import SMALL


def choose_area(pending, now, w):
    def priority(i):
        size, long_lived = pending[i]
        remaining = w + i - now
        assert long_lived or remaining > 0
        return (long_lived, size if long_lived else max(size - SMALL, 0) * remaining, i)

    return sorted(pending, key=priority, reverse=True)[:4]


def measure(job):
    root, k, stops, drops, w = job
    sizes = read(root / (k + ".json"))["sizes"]
    return k, replay(sizes, w, stops, drops, "longest", CAPS[w], choose_area)


def main(root, base):
    hashes = read(root / "lengths.json")
    benchmark = read(root / "caps.json")["results"]
    results = {}
    for w, cap in CAPS.items():
        cases = read(base / f"gpu-{w}/cases.json")
        drops = schedule(max(v["n"] for v in cases.values()), w)
        jobs = []
        for k, c in cases.items():
            assert reader.sha(root / (k + ".json")) == hashes[k]
            stops = {q["start"] + d for q in c["asks"].values() for d in (0, 570)} | {
                c["n"]
            }
            jobs.append((root, k, stops, drops, w))
        with ProcessPoolExecutor(4) as pool:
            rows = dict(pool.map(measure, jobs))
        diffs = {
            k: rows[k]["totals"]["inputs"]
            - benchmark[str(w)]["rows"][k][f"longest_{cap}"]["totals"]["inputs"]
            for k in rows
        }
        print(w, sum(diffs.values()), diffs)
        results[str(w)] = {
            "rows": rows,
            "delta_inputs": diffs,
            "sum": sum(diffs.values()),
        }
    write(root / "area.json", {"at": reader.now(), "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve(), a.base.resolve())
