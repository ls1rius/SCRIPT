"""Reconstruct only verified readouts, replay changed branches with a score gate."""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_bits import digest, direct
from script.audit_prefix_bits import spec as verify_source
from script.run_twin_capacity_order import LEASE, freeze, pilot, read, reader, write
from script.run_twin_packet_reader import check, make_case
from script_core.prefix_bits import BUDGET, COUNT, HEADER, packet, pixels

DESIGN = "c2b59a700f9436a297a1dabb629041a93a627fef56937829d4e88d7c06b3aab5"
ENTRY = "script/run_prefix_bits_qa.py"
MODES = {"P": "pool", "F": "fixed", "G": "greedy"}
REF = {"P": "E", "F": "E", "G": "A"}
EIGHT = (BUDGET - COUNT.size) // 8 - HEADER.size


def independent(x):
    b = packet(x)
    for s in range(6):
        y = pixels(s, b)
        assert np.array_equal(y, direct(x, s))
        if len(b) <= EIGHT:
            return y, s
        if s < 5:
            b = packet(y, s + 1)
    raise AssertionError("over cap")


def render(ref, items, times):
    out = []
    for x, r, t in zip(ref, items, times, strict=True):
        assert digest(x) == r["raw"] and r["t"] == t
        y = direct(x, r["shift"])
        assert digest(y) == r["sha"]
        out.append(y)
    return np.stack(out)


def collect(root, save=False):
    cv2.setNumThreads(1)
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    src, prior = [ROOT / plan[k] for k in ("source", "prior")]
    verify_source(src)
    assert (
        reader.sha(prior / "design.json") == plan["prior_sha"]
        and reader.sha(prior / "7b_report.json") == plan["prior_report"]
    )
    trace = read(src / "report.json")
    assert trace["complete"] and trace["design"] == plan["sha"]
    cases, groups, meta = check(prior, "7b")
    folder = root / "7b/frames"
    if save:
        folder.mkdir(parents=True)
    tasks = {}
    assignments = {}
    shifts = {}

    def add(tag, rec, img):
        assert tag not in tasks
        tasks[tag] = rec
        path = folder / (tag + ".npy")
        if save:
            np.save(path, img, allow_pickle=False)
        assert np.array_equal(np.load(path, allow_pickle=False), img)

    for uid, c in cases.items():
        row = read(src / "rows" / (uid + ".json"))
        assert row["design"] == plan["sha"] and row["uid"] == uid
        x = np.load(prior / "readouts" / (uid + ".npy"), allow_pickle=False)
        chosen = {}
        assignments[uid] = {}
        for mode, tag in MODES.items():
            base = REF[mode]
            seq = c["arms"][base + "N"]
            ref = x[seq]
            times = [c["times"][i] for i in seq]
            rec = make_case(c)
            rec["times"] = times
            if not tasks:
                add(
                    "anchor_" + uid,
                    dict(rec, archived={a: c["archived"]["E" + a] for a in "NB"}),
                    ref,
                )
            if mode == "G":
                im, s = zip(*(independent(z) for z in ref), strict=True)
                img = np.stack(im)
                shifts[uid] = list(s)
            else:
                img = render(ref, row[tag]["frames"], times)
            name = None
            if not np.array_equal(img, ref):
                for old, arr in chosen.items():
                    if tasks[old] == rec and np.array_equal(arr, img):
                        name = old
                        break
                if name is None:
                    name = mode + "_" + uid
                    add(name, rec, img)
                    chosen[name] = img
            assignments[uid][mode] = name
    assert len(assignments) == 700
    path = root / "7b/greedy_shifts.json"
    if save:
        write(path, shifts)
    assert read(path) == shifts
    return prior, tasks, assignments, groups, meta, reader.sha(src / "report.json")


def prepare(root):
    prior, tasks, assignments, _, _, digest = collect(root, True)
    d = root / "7b"
    write(d / "cases.json", tasks)
    write(d / "assignments.json", assignments)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "model": str(reader.MODEL_7B),
            "questions": len(tasks),
            "trace": digest,
            "parent": reader.sha(prior / "7b_report.json"),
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
