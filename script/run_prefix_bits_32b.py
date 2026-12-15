"""32B comparison of exact and greedy sampling under the same one MiB cap."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_scale import paired
from script.report_prefix_bits_qa import aggregate
from script.report_twin_capacity_order import check
from script.run_prefix_bits_qa import LEASE, freeze, pilot, read, reader, write

DESIGN = "6e42a74824c8ea5935a9946dc4b1e80c13b840f932eb4a49676648cac995bd03"
ENTRY = "script/run_prefix_bits_32b.py"


def inputs(root, save=False):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    prior = ROOT / cfg["prior"]
    qa = ROOT / cfg["qa"]
    src = qa / "7b"
    assert reader.sha(qa / "design.json") == cfg["qa_design"]
    assert reader.sha(src / "frozen_hashes.json") == cfg["inputs_sha"]
    reader.clean.verify(src)
    assert reader.sha(prior / "32b_report.json") == cfg["prior_report"]
    cases, groups, meta = check(prior, "32b")
    tasks = read(src / "cases.json")
    a = next(iter(tasks))
    assert a.startswith("anchor_") and len(tasks) == 848
    orig = read(prior / "32b/shards/s0" / (a[7:] + ".json"))
    tasks[a]["archived"] = {k: orig["E" + k] for k in "NB"}
    assert [u for u, c in tasks.items() if "archived" in c] == [a]
    assignments = read(src / "assignments.json")
    assert set(assignments) == cases.keys() and len(assignments) == 700
    assert set(tasks) - {a} == {
        k for z in assignments.values() for k in z.values() if k
    }
    d = root / "32b"
    if save:
        (d / "frames").mkdir(parents=True)
    for name in tasks:
        link = d / "frames" / (name + ".npy")
        ref = (src / "frames" / link.name).resolve(strict=True)
        if save:
            link.symlink_to(ref)
        assert link.resolve(strict=True) == ref
    sha = reader.sha(ROOT / cfg["source"] / "report.json")
    assert read(src / "protocol.json")["trace"] == sha
    if save:
        write(d / "cases.json", tasks)
        write(d / "assignments.json", assignments)
        write(
            d / "protocol.json",
            {
                "model": str(reader.MODEL),
                "size": "32b",
                "at": reader.now(),
                "lease": LEASE["32b"],
                "trace": sha,
                "parent": cfg["prior_report"],
                "questions": len(tasks),
            },
        )
        freeze(d, design=DESIGN)
        print("prepared", len(tasks), flush=True)
    return prior, tasks, assignments, groups, meta, sha


def report(root):
    result = aggregate(root, inputs(root), "32b", DESIGN)
    rows = result["rows"]
    keys = [r["stem"] for r in rows]
    vals = {k: np.array([r[k + "N"]["common_rule"] for r in rows]) for k in "EAFGP"}
    primary = paired(keys, vals["F"] - vals["G"])
    assert primary["ci95"] == result["all"]["tests"]["FG_N"]["common_rule"]["ci95"]
    result.update(
        primary=primary,
        passed=primary["ci95"][0] > 0 and primary["sign_p"] < 0.05,
        change=paired(keys, vals["F"] - vals["G"] - vals["E"] + vals["A"]),
    )
    write(root / "report.json", result)
    print(primary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        inputs(d, True)
    elif a.cmd == "report":
        report(d)
    else:
        assert read(d / "protocol.json")["model"] == str(reader.MODEL)
        if a.cmd == "supervise":
            assert a.gpu
            reader.ROOT = d / "runtime"
            reader.ENTRY = ENTRY
            reader.GPU_COUNT = 1
            reader.LEASE_MIB = LEASE["32b"]
            reader.supervise(d, list(a.gpu))
        else:
            reader.clean.verify(d)
            os.environ["VIDEOAGENT_LEASES_MIB"] = str(LEASE["32b"])
            pilot.work(d, ["N", "B"], large=True)
