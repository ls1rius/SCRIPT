"""Replay new slot policies through a frozen untimed reader with exact input reuse."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_minimax import DESIGN, spec
from script.run_prefix_bits_qa import (
    LEASE,
    check,
    digest,
    freeze,
    make_case,
    pilot,
    read,
    reader,
    write,
)
from script_core.minimax_bank import CAPS

ENTRY = "script/run_minimax.py"
ORDER = tuple(CAPS)
BASE = {"G": "A", "F": "E"}


def data(root, mode, save=False):
    cfg = spec(root)
    trace = read(root / "audit.json")
    assert trace["design"] == DESIGN and trace["complete"]
    prior = ROOT / cfg["prior"]
    prev = ROOT / cfg["qa" if mode == "7b" else "large"] / mode
    reader.clean.verify(prev)
    old = read(prev / "assignments.json")
    assert old == read(ROOT / cfg["qa"] / "7b/assignments.json")
    cases, groups, meta = check(prior, mode)
    folder = root / mode / "frames"
    if save:
        folder.mkdir(parents=True)
    tasks = {}
    routes = {}
    for u, c in cases.items():
        f = root / "rows" / (u + ".json")
        assert reader.sha(f) == trace["rows"][u]
        row = read(f)
        assert row["n"] == c["n"] and row["uid"] == u
        if not tasks:
            v = read(prior / mode / "shards/s0" / (u + ".json"))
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
        known = {}
        routes[u] = {}
        for tag in ("G", "F", "Q8", "Q9", "Q11"):
            rec = make_case(c)
            rec["times"] = [v["t"] for v in row[tag]]
            assert len(rec["times"]) == 8 and rec["times"] == sorted(set(rec["times"]))
            sig = tuple((v["t"], v["sha"]) for v in row[tag])
            if tag in BASE:
                name = old[u][tag]
                route = ["old", name] if name else ["raw", BASE[tag]]
                indices = c["arms"][BASE[tag] + "N"]
                assert rec["times"] == [c["times"][j] for j in indices]
                x = (
                    np.load(prev / "frames" / (name + ".npy"), allow_pickle=False)
                    if name
                    else np.load(prior / "readouts" / (u + ".npy"), allow_pickle=False)[
                        indices
                    ]
                )
            else:
                name = tag + "_" + u
                src = root / "inputs" / (name + ".npy")
                x = np.load(src, allow_pickle=False)
                route = known.get(sig)
                if route is None:
                    dst = folder / src.name
                    if save:
                        os.link(src, dst)
                    assert reader.sha(src) == reader.sha(dst)
                    tasks[name] = rec
                    route = ["new", name]
            assert [digest(y) for y in x] == [v["sha"] for v in row[tag]]
            known[sig] = route
            routes[u][tag] = {"route": route}
    return prior, prev, tasks, routes, groups, meta


def prepare(root, mode):
    prior, prev, tasks, routes, _, _ = data(root, mode, True)
    d = root / mode
    write(d / "cases.json", tasks)
    write(d / "routes.json", routes)
    write(
        d / "protocol.json",
        {
            "size": mode,
            "questions": len(tasks),
            "lease": LEASE[mode],
            "parent": reader.sha(prior / (mode + "_report.json")),
            "previous": reader.sha(prev / "frozen_hashes.json"),
            "at": reader.now(),
            "model": str(reader.MODEL_7B if mode == "7b" else reader.MODEL),
        },
    )
    freeze(d, design=DESIGN)
    print(mode, "prepared", len(tasks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=list(LEASE))
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        assert a.mode
        if a.mode == "32b":
            assert read(d / "7b_report.json")["passed"]
            assert read(ROOT / read(d / "design.json")["large"] / "report.json")[
                "passed"
            ]
        prepare(d, a.mode)
    else:
        mode = read(d / "protocol.json")["size"]
        if a.cmd == "supervise":
            assert a.gpu
            reader.ROOT = d / "runtime"
            reader.ENTRY = ENTRY
            reader.GPU_COUNT = 1
            reader.LEASE_MIB = LEASE[mode]
            reader.supervise(d, list(a.gpu))
        else:
            reader.clean.verify(d)
            os.environ["VIDEOAGENT_LEASES_MIB"] = str(LEASE[mode])
            pilot.work(d, ["N", "B"], large=mode == "32b")
