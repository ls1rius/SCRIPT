"""Only edit raw-identical positions with unequal saved precisions."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_bits_qa import (
    LEASE,
    direct,
    freeze,
    make_case,
    pilot,
    read,
    reader,
    render,
    write,
)

DESIGN = "be90338e9aa712d803ebf2a2472cf80188f9f65ee855af525f2b7edd2a408185"
ENTRY = "script/run_bits_swap.py"


def edits(raw, p, shifts):
    assert raw.shape == p.shape and raw.shape[:2] == (2, 8)
    out = {"S": p.copy(), "C": p.copy()}
    touched = []
    for j in range(8):
        if not np.array_equal(raw[0, j], raw[1, j]) or np.array_equal(p[0, j], p[1, j]):
            continue
        touched.append(j)
        out["S"][:, j] = p[::-1, j]
        worst = max(shifts[0][j], shifts[1][j])
        assert shifts[0][j] != shifts[1][j]
        for i in range(2):
            out["C"][i, j] = direct(p[i, j], worst)
        assert np.array_equal(out["C"][0, j], out["C"][1, j])
        assert np.array_equal(out["C"][0, j], direct(raw[0, j], worst))
    return touched, out


def collect(root, save=False):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    src, qa, prior = [ROOT / plan[k] for k in ("trace", "qa", "prior")]
    assert reader.sha(src / "report.json") == plan["sha"]
    assert reader.sha(qa / "design.json") == plan["qa_sha"]
    assert reader.sha(prior / "7b_report.json") == plan["prior_report"]
    for d in (prior, qa):
        reader.clean.verify(d / "7b")
    cases = read(prior / "7b/cases.json")
    assign = read(qa / "7b/assignments.json")
    pairs = read(src / "report.json")["pairs"]
    folder = root / "7b/frames"
    if save:
        folder.mkdir(parents=True)
    tasks = {}
    mapping = {}

    def add(tag, rec, x):
        path = folder / (tag + ".npy")
        assert tag not in tasks
        tasks[tag] = rec
        if save:
            np.save(path, x, allow_pickle=False)
        assert np.array_equal(np.load(path, allow_pickle=False), x)

    for pair, z in pairs.items():
        if z["pool"]["introduced"] == 0:
            continue
        raw = []
        p = []
        shifts = []
        ids = [pair + "_" + b for b in "AB"]
        for u in ids:
            c = cases[u]
            rec = make_case(c)
            ref = np.load(prior / "readouts" / (u + ".npy"), allow_pickle=False)[
                c["arms"]["EN"]
            ]
            if not tasks:
                add(
                    "anchor_" + u,
                    dict(rec, archived={a: c["archived"]["E" + a] for a in "NB"}),
                    ref,
                )
            items = read(src / "rows" / (u + ".json"))["pool"]["frames"]
            x = render(ref, items, rec["times"])
            loc = assign[u]["P"]
            baseline = (
                np.load(qa / "7b/frames" / (loc + ".npy"), allow_pickle=False)
                if loc
                else ref
            )
            assert np.array_equal(baseline, x)
            raw.append(ref)
            p.append(x)
            shifts.append([r["shift"] for r in items])
        assert make_case(cases[ids[0]]) == make_case(cases[ids[1]])
        touched, replaced = edits(np.stack(raw), np.stack(p), shifts)
        assert len(touched) == z["pool"]["introduced"]
        row = {"positions": touched, "identical": np.array_equal(raw[0], raw[1])}
        for tag, arr in replaced.items():
            row[tag] = []
            for u, x, y in zip(ids, arr, p, strict=True):
                name = None
                if not np.array_equal(x, y):
                    name = tag + "_" + u
                    add(name, rec, x)
                row[tag].append(name)
        mapping[pair] = row
    assert len(mapping) == 19 and sum(z["identical"] for z in mapping.values()) == 3
    assert sum(len(z["positions"]) for z in mapping.values()) == 23
    return prior, tasks, mapping, qa, assign, plan["sha"]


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
