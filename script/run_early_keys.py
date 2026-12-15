"""Probe-time versus proactive key computation, all metadata included."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_schedule import prepare, work
from script.run_live_index import CAPACITY, check_last, lists, read, reader, tape, write
from script_core.early_keys import STAMP, EarlyKeys

ENTRY = "script/run_early_keys.py"
DESIGN = "7c48049d17380c301e59c7824f0abcf18b5581798fc032afb019a41ae74b88e4"
POLICIES = ["fixed", "early"]


def replay(out, rec, policy, encode, sim):
    key = rec["key"]
    ref = read(out / "ref/s0" / (key + ".json"))
    probes = {p["n"]: p for p in ref["probes"]}
    assert all(p["differences"] == 0 for p in probes.values())
    x = EarlyKeys()
    total = peak = update = lost = writes = 0
    steps = []

    def count(images):
        nonlocal total
        total += len(images)
        return encode(images)

    with (out / "tapes" / key).open("rb") as handle:
        for n, packet in enumerate(tape(handle), 1):
            before = total
            new = {i for i in x.state.keys if i >= x.last}
            start = time.perf_counter()
            cost = x.push(packet, count, early=policy == "early")
            update += time.perf_counter() - start
            assert total - before == cost
            writes += cost
            lost += len(new - set(x.state.records))
            if packet is not None:
                assert x.state.records[n - 1] == packet
            peak = max(peak, x.state.size + STAMP.size)
            if n in probes:
                assert n <= x.deadline
                data = x.dump()
                x = EarlyKeys.restore(data)
                assert len(data) == x.state.size + STAMP.size and x.dump() == data
                before = total
                start = time.perf_counter()
                scores = sim(x.query(count))
                selected = lists(scores).tolist()
                elapsed = time.perf_counter() - start
                assert selected == probes[n]["selected"] and total - before <= 48
                peak = max(peak, len(x.dump()))
                steps.append(
                    {
                        "n": n,
                        "extra": total - before,
                        "selected": selected,
                        "ms": elapsed * 1000,
                    }
                )
    assert x.state.n == rec["n"] and len(steps) == len(probes) and peak <= CAPACITY
    assert not check_last(
        x.state,
        out / "fixed" / key,
        steps,
        read(out / "probes" / (key + ".json"))["reference_scores"],
    )
    return {
        "n": x.state.n,
        "peak": peak,
        "steps": steps,
        "writes": writes,
        "lost": lost,
        "update_ms": update * 1000,
        "total": total,
    }


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    results = {}
    for policy in POLICIES:
        cases = [
            read(out / "shards/s0" / (r["key"] + "." + policy + ".json"))
            for r in read(out / "protocol.json")["captures"]
        ]
        steps = [p for c in cases for p in c["steps"]]
        queries = sum(len(p["selected"]) for p in steps)
        assert queries == 600 and len(steps) == 50
        writes = sum(c["writes"] for c in cases)
        reads = sum(s["extra"] for s in steps)
        assert sum(c["total"] for c in cases) == writes + reads
        ms = [s["ms"] for s in steps]
        results[policy] = {
            "queries": queries,
            "peak_bytes": max(c["peak"] for c in cases),
            "lost": sum(c["lost"] for c in cases),
            "writes": writes,
            "reads": reads,
            "total": writes + reads,
            "histogram": {
                str(i): sum(s["extra"] == i for s in steps) for i in (0, 16, 32, 48)
            },
            "mean_query_ms": float(np.mean(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "mean_update_ms": sum(c["update_ms"] for c in cases)
            / sum(c["n"] for c in cases),
        }
    checks = {
        k: (
            r["total"] == 1856
            and r["lost"] == 0
            and r["reads"] == (800 if k == "early" else 1376)
        )
        for k, r in results.items()
    }
    write(
        out / "report.json",
        {"at": reader.now(), "complete": True, "results": results, "predicted": checks},
    )
    print(results, checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), design=DESIGN)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root, runner=replay, policies=POLICIES)
    else:
        report(root)
