"""Frozen untimed 7B reader for independently stored first-half frames."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_half_gap import DESIGN, digest, read, reader, spec, write
from script.run_prefix_bits_qa import LEASE, check, freeze, make_case, pilot
from script_core.half_gap import guaranteed

ENTRY = "script/run_half_gap.py"


def data(root, save=False):
    cfg, base = spec(root)
    prior = ROOT / base["prior"]
    previous = ROOT / cfg["source"]
    audit = read(root / "audit.json")
    assert audit["complete"] and audit["design"] == DESIGN
    reader.clean.verify(previous / "7b")
    cases, groups, meta = check(prior, "7b")
    tasks = {}
    folder = root / "7b/frames"
    if save:
        folder.mkdir(parents=True)
    for u, c in cases.items():
        if not tasks:
            v = read(prior / "7b/shards/s0" / (u + ".json"))
            rec = make_case(c)
            rec["archived"] = {a: v["E" + a] for a in "NB"}
            name = "anchor_" + u
            tasks[name] = rec
            x = np.load(prior / "readouts" / (u + ".npy"), allow_pickle=False)[
                c["arms"]["EN"]
            ]
            dst = folder / (name + ".npy")
            if save:
                np.save(dst, x, allow_pickle=False)
            assert np.array_equal(np.load(dst, allow_pickle=False), x)
        f = root / "rows" / (u + ".json")
        assert reader.sha(f) == audit["rows"][u]
        row = read(f)
        assert row["n"] == c["n"] and row["uid"] == u
        rec = make_case(c)
        view = row["H11"]
        rec["times"] = [v["t"] for v in view]
        pos = [v["i"] for v in view]
        assert (
            len(pos) == 8 and sorted(set(pos)) == pos and pos[-1] < (row["n"] + 1) // 2
        )
        assert guaranteed(row["n"], pos, 3) and rec["times"] == sorted(
            set(rec["times"])
        )
        name = "H11_" + u
        tasks[name] = rec
        src = root / "inputs" / (u + ".npy")
        dst = folder / (name + ".npy")
        if save:
            os.link(src, dst)
        x = np.load(dst, allow_pickle=False)
        assert x.shape == (8, 196, 336, 3) and x.dtype == np.uint8
        assert [digest(y) for y in x] == [v["sha"] for v in view]
    assert len(tasks) == 701
    return prior, previous, tasks, groups, meta


def prepare(root):
    prior, previous, tasks, _, _ = data(root, True)
    d = root / "7b"
    write(d / "cases.json", tasks)
    write(
        d / "protocol.json",
        {
            "size": "7b",
            "questions": len(tasks),
            "lease": LEASE["7b"],
            "at": reader.now(),
            "parent": reader.sha(prior / "7b_report.json"),
            "previous": reader.sha(previous / "7b/frozen_hashes.json"),
            "audit": reader.sha(root / "audit.json"),
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("prepared", len(tasks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.supervise(d, list(a.gpu))
    else:
        reader.clean.verify(d)
        os.environ["VIDEOAGENT_LEASES_MIB"] = str(LEASE["7b"])
        pilot.work(d, ["N", "B"], large=False)
