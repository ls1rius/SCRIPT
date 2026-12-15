"""Benchmark returning CLIP features to the live bounded state after a probe."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_schedule import prepare, work
from script.run_live_index import (
    LiveIndex,
    check_last,
    lists,
    read,
    reader,
    tape,
    write,
)
from script_core.long_memory import CAPACITY

ENTRY = "script/run_key_writeback.py"
DESIGN = "5dd92cb6c608dce03678051c41d353890f1499ecd24f971a60edce6162dd6c2d"
POLICIES = ["15", "31", "192"]


def replay(out, rec, policy, encode, sim):
    k = rec["key"]
    ref = read(out / "ref/s0" / (k + ".json"))
    probes = {p["n"]: p for p in ref["probes"]}
    assert all(p["differences"] == 0 for p in probes.values())
    state = LiveIndex()
    total = 0

    def count(images):
        nonlocal total
        total += len(images)
        return encode(images)

    curve = []
    checks = []
    with (out / "tapes" / k).open("rb") as f:
        for buf in tape(f):
            begin = time.perf_counter()
            cost, drop = state.push(buf, count, allowance=int(policy))
            elapsed = time.perf_counter() - begin
            curve.append(
                [state.n, state.size, len(state.pending), cost, drop, elapsed * 1000]
            )
            if state.n in probes:
                state = LiveIndex.restore(state.dump())
                before = total
                start = time.perf_counter()
                y = lists(sim(state.retrieve_keys(count, writeback=True)))
                ms = (time.perf_counter() - start) * 1000
                assert state.size <= CAPACITY
                assert total - before == 16 * ((curve[-1][2] + 15) // 16)
                gold = probes[state.n]["selected"]
                checks.append(
                    {
                        "n": state.n,
                        "selected": y.tolist(),
                        "queries": len(gold),
                        "mismatch": int((y != gold).any(axis=1).sum()),
                        "extra": total - before,
                        "pending_after": len(state.pending),
                        "bytes_after": state.size,
                        "ms": ms,
                    }
                )
    drift = check_last(
        state,
        out / "fixed" / k,
        checks,
        read(out / "probes" / (k + ".json"))["reference_scores"],
    )
    assert len(curve) == rec["n"] and len(checks) == len(probes)
    assert total == sum(r[3] for r in curve) + sum(r["extra"] for r in checks)
    return {"curve": curve, "probes": checks, "archived": drift, "total": total}


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    result = {}
    for p in POLICIES:
        cases = [
            read(out / "shards/s0" / (rec["key"] + "." + p + ".json"))
            for rec in read(out / "protocol.json")["captures"]
        ]
        curve = np.array([v for c in cases for v in c["curve"]])
        checks = [v for c in cases for v in c["probes"]]
        warm = [v for c in cases for v in c["probes"][1:]]
        assert len(checks) == 50 and sum(v["queries"] for v in checks) == 600

        def quant(z):
            return np.percentile([v["extra"] for v in z], [50, 95, 100]).tolist()

        peak = max(int(curve[:, 1].max()), max(v["bytes_after"] for v in checks))
        assert peak <= CAPACITY
        result[p] = {
            "peak_bytes": peak,
            "max_pending": int(curve[:, 2].max()),
            "drops": int(curve[:, 4].sum()),
            "max_after": max(v["pending_after"] for v in checks),
            "writes": int(curve[:, 3].sum()),
            "reads": sum(v["extra"] for v in checks),
            "total": sum(c["total"] for c in cases),
            "p50_95_max": quant(checks),
            "warm_p50_95_max": quant(warm),
            "ms_per_update": float(curve[:, 5].mean()),
            "ms_per_probe": float(np.mean([v["ms"] for v in checks])),
            "mismatch": sum(v["mismatch"] for v in checks),
            "end_mismatch": sum(c["archived"] for c in cases),
        }
    write(
        out / "report.json", {"at": reader.now(), "complete": True, "results": result}
    )
    print(result)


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
