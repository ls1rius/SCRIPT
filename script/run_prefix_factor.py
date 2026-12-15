"""Cross inclusion times with per-frame byte quotas, verifying both old arms."""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_bits_qa import (
    EIGHT,
    LEASE,
    check,
    digest,
    direct,
    freeze,
    make_case,
    pilot,
    read,
    reader,
    write,
)
from script_core.prefix_bits import LIMIT, packet, pixels

DESIGN = "5b43746daa8e916513380989cfe05b0fe5faccaa6417d3e66a62af35cbdd7100"
ENTRY = "script/run_prefix_factor.py"
BASE = {"F": "E", "W": "E", "G": "A", "U": "A"}
ORDER = ("F", "G", "W", "U")


def encode_both(x):
    out = []
    for s in range(6):
        # Independent generation from the current RGB, never a restored old image.
        blob = packet(x, s)
        if len(blob) <= EIGHT and not out:
            out.append((s, pixels(s, blob)))
        if len(blob) <= LIMIT:
            out.append((s, pixels(s, blob)))
            break
    assert len(out) == 2 and out[0][0] <= out[1][0]
    for shift, im in out:
        assert np.array_equal(im, direct(x, shift))
    return out


def cell_inputs(c, x):
    both = [encode_both(y) for y in x]
    cells = {}
    for tag in ORDER:
        indices = c["arms"][BASE[tag] + "N"]
        assert len(indices) == 8 and indices == sorted(set(indices))
        rec = make_case(c)
        rec["times"] = [c["times"][i] for i in indices]
        shifts, frames = zip(
            *(both[i][int(tag in ("F", "U"))] for i in indices), strict=True
        )
        cells[tag] = (rec, np.stack(frames), list(shifts))
    return cells


def data(root, mode, save=False):
    cv2.setNumThreads(1)
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    trace, prior, qa, large = [
        ROOT / cfg[k] for k in ("source", "prior", "qa", "large")
    ]
    assert reader.sha(trace / "report.json") == cfg["trace_sha"]
    assert reader.sha(qa / "7b/frozen_hashes.json") == cfg["frozen_sha"]
    assert reader.sha(large / "design.json") == cfg["large_sha"]
    prev = (qa if mode == "7b" else large) / mode
    reader.clean.verify(prev)
    old = read(prev / "assignments.json")
    assert old == read(qa / "7b/assignments.json")
    shifts = read(qa / "7b/greedy_shifts.json")
    cases, groups, meta = check(prior, mode)
    folder = root / mode / "frames"
    if save:
        folder.mkdir(parents=True)

    def add(name, q, img):
        assert name not in tasks
        tasks[name] = q
        path = folder / (name + ".npy")
        if save:
            np.save(path, img, allow_pickle=False)
        assert np.array_equal(np.load(path, allow_pickle=False), img)

    tasks = {}
    routes = {}
    for uid, c in cases.items():
        x = np.load(prior / "readouts" / (uid + ".npy"), allow_pickle=False)
        if not tasks:
            v = read(prior / mode / "shards/s0" / (uid + ".json"))
            rec = make_case(c)
            rec["archived"] = {a: v["E" + a] for a in "NB"}
            add("anchor_" + uid, rec, x[c["arms"]["EN"]])
        row = read(trace / "rows" / (uid + ".json"))
        result = {}
        known = []
        for tag, (q, img, s) in cell_inputs(c, x).items():
            base = BASE[tag]
            original = x[c["arms"][base + "N"]]
            if tag in ("F", "G"):
                name = old[uid][tag]
                if tag == "F":
                    ref = row["fixed"]["frames"]
                    assert [r["shift"] for r in ref] == s
                    assert [digest(y) for y in img] == [r["sha"] for r in ref]
                else:
                    assert s == shifts[uid]
                saved = (
                    np.load(prev / "frames" / (name + ".npy"), allow_pickle=False)
                    if name
                    else original
                )
                assert np.array_equal(img, saved)
                route = ["old", name] if name else ["raw", base]
            elif np.array_equal(img, original):
                route = ["raw", base]
            else:
                route = next(
                    (v for r, y, v in known if r == q and np.array_equal(y, img)), None
                )
                if route is None:
                    name = tag + "_" + uid
                    add(name, q, img)
                    route = ["new", name]
            known.append((q, img, route))
            result[tag] = {"route": route, "shifts": s}
        routes[uid] = result
    assert len(routes) == 700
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
