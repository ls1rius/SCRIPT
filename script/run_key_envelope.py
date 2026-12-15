"""Check a worst-case time interval on real video payloads."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_schedule import prepare, work
from script.run_live_index import (
    CAPACITY,
    LiveIndex,
    check_last,
    lists,
    probe,
    read,
    reader,
    tape,
    write,
)
from script_core.sealed_index import BLOCK

ENTRY = "script/run_key_envelope.py"
DESIGN = "fb1b49b5e6ce76e177d891c7bcf3889c0aa198e86a247e9f7c31e892aa6f349e"
POLICIES = ["192", "32", "48"]


def replay(out, rec, policy, encode, sim):
    key = rec["key"]
    state = LiveIndex()
    total = 0
    peak = 0
    last = 0
    steps = []
    probes = {192, 217, *range(439, rec["n"] + 1, 300), rec["n"]}

    def count(images):
        nonlocal total
        total += len(images)
        return encode(images)

    with (out / "tapes" / key).open("rb") as f:
        for packet in tape(f):
            _, drop = state.push(packet, count, allowance=int(policy))
            peak = max(peak, state.size + len(state.pending) * BLOCK)
            assert peak <= CAPACITY and not drop and len(state.pending) <= int(policy)
            if state.n == 292:
                witness = {
                    "pending": len(state.pending),
                    "newly_encoded": total - last,
                    "new_arrivals": sum(i >= 217 for i in state.records),
                }
            if state.n in probes:
                data = state.dump()
                state = LiveIndex.restore(data)
                assert state.dump() == data
                before = total
                scores = sim(state.retrieve_keys(count, writeback=True))
                assert not state.pending and np.isfinite(scores).all()
                stop = {
                    "n": state.n,
                    "writes": before - last,
                    "extra": total - before,
                    "total": total - last,
                    "scores": scores.tolist(),
                    "selected": lists(scores).tolist(),
                }
                last = total
                if policy == "192":
                    audit = probe(state.dump(), encode, sim)
                    assert (
                        audit["max_delta"] == 0
                        and not audit["different_values"]
                        and audit["selected"] == stop["selected"]
                    )
                steps.append(stop)
    assert [p["n"] for p in steps] == sorted(probes)
    assert not check_last(
        state,
        out / "fixed" / key,
        steps,
        read(out / "probes" / (key + ".json"))["reference_scores"],
    )
    return {
        "n": state.n,
        "peak_all_keys": peak,
        "total": total,
        "witness": witness,
        "steps": steps,
    }


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    results = {}
    for rec in read(out / "protocol.json")["captures"]:
        key = rec["key"]
        results[key] = {}
        for policy in POLICIES:
            x = read(out / "shards/s0" / (key + "." + policy + ".json"))
            if policy == "192":
                reference = x
            steps = x["steps"]
            diff = []
            for s, other in zip(steps, reference["steps"], strict=True):
                assert (
                    s["n"] == other["n"]
                    and s["selected"] == other["selected"]
                    and s["scores"] == other["scores"]
                )
                assert (
                    s["extra"] <= int(policy) and s["total"] == s["writes"] + s["extra"]
                )
                diff.append(s["total"] - other["total"])
            assert steps[2]["n"] == 439 and diff[2] == (16 if policy == "32" else 0)
            assert min(diff) >= 0 and (policy == "32" or max(diff) == 0)
            assert (
                x["witness"]["new_arrivals"] == 49 and steps[2]["total"] == 96 + diff[2]
            )
            assert x["total"] == sum(s["total"] for s in steps)
            results[key][policy] = {
                "queries": sum(len(s["scores"]) for s in steps),
                "total": x["total"],
                "extra_total": sum(diff),
                "witness": x["witness"],
                "peak_all_keys": x["peak_all_keys"],
                "max_query": max(s["extra"] for s in steps),
                "to439": [steps[2]["writes"], steps[2]["extra"]],
            }
    write(
        out / "report.json", {"at": reader.now(), "complete": True, "results": results}
    )
    print(results)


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
