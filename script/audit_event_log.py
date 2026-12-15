"""Bounded FIFO comparison over every incoming event with a full-prefix audit."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.collect_structured import read, reader, write
from script_core.event_log import Log
from script_core.structured_events import code

DESIGN = "799a60251c050a74f06b248c8a0a68906bb32677b5965873209edbd4c0c0e7fd"


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"] / "events.json"
    assert reader.sha(src) == cfg["sha"]
    streams = {
        k: [(v["time"], code(v["noun"]), code(v["verb"])) for v in x["events"]]
        for k, x in read(src).items()
        if x["split"] == "fresh"
    }
    assert len(streams) == 431
    totals = {}
    details = {}
    for size in cfg["budgets"]:
        for codec in ("raw", "dictionary", "zlib"):
            label = f"{codec}_{size}"
            details[label] = {}
            sums = Counter()
            for k, stream in streams.items():
                b = Log(size, codec)
                first = 0
                for n, evt in enumerate(stream, 1):
                    start = time.process_time_ns()
                    b.push(*evt)
                    sums["write_ns"] += time.process_time_ns() - start
                    restored = Log(size, codec)
                    restored.data[:] = b.data
                    assert restored.count == n and len(restored.data) == size
                    start = time.process_time_ns()
                    out = restored.entries()
                    sums["read_ns"] += time.process_time_ns() - start
                    assert first <= n - len(out) < n and out == stream[n - len(out) : n]
                    first = n - len(out)
                    b = restored
                current = {e[1]: e for e in stream}
                last = {e[1]: e for e in out}
                assert all(current[w] == v for w, v in last.items())
                r = {
                    "kept": len(out),
                    "total": n,
                    "all": int(n == len(out)),
                    "latest": len(last),
                    "keys": len(current),
                }
                details[label][k] = r
                sums.update(r)
            totals[label] = sums
            print(label, sums, flush=True)
    write(
        root / "report.json",
        {
            "complete": True,
            "design": DESIGN,
            "at": reader.now(),
            "stats": totals,
            "details": details,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
