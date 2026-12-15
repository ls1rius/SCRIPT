"""Replay only changed checked pixels and one unchanged calibration input."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_capacity_order import check
from script.run_twin_capacity_order import LEASE, freeze, pilot, read, reader, write
from script_core.twin_pool import BUDGET, LIMIT, YUV

DESIGN = "cc4b20a89d8e756ab7f2378f3b7cb5492bc76354b6b268d45f2132d6837e9958"
ENTRY = "script/run_twin_packet_reader.py"
MODES = {"P": "pooled", "F": "fixed"}


def validate(v, reference, path, pooled):
    assert v["peak"] <= BUDGET and v["changed"] == sum(x > 0 for x in v["errors"])
    assert path.is_file() == bool(v["changed"])
    img = np.load(path, allow_pickle=False) if v["changed"] else reference
    assert img.dtype == np.uint8 and img.shape == reference.shape == (8, 196, 336, 3)
    assert hashlib.sha256(img).hexdigest() == v["digest"]
    errors = np.abs(img.astype(np.int16) - reference).sum(axis=(1, 2, 3)).tolist()
    assert errors == v["errors"]
    for code, err in zip(v["codes"], errors, strict=True):
        assert code == -YUV or (0 < code <= (BUDGET if pooled else LIMIT) and err == 0)
    return img


def make_case(c):
    return {k: c[k] for k in ["question", "options"]} | {
        "times": [c["times"][i] for i in c["arms"]["EN"]],
        "arms": {"N": list(range(8)), "B": [0, 6, 5, 4, 3, 2, 1, 7]},
        "clock": {k: list(range(8)) for k in "NB"},
        "untimed": ["N", "B"],
    }


def collect(root, save=False):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src, prior = [ROOT / spec[k] for k in ["source", "prior"]]
    assert (
        reader.sha(src / "design.json") == spec["sha"]
        and reader.sha(prior / "design.json") == spec["prior_sha"]
    )
    trace = read(src / "report.json")
    assert trace["complete"] and trace["design"] == spec["sha"]
    cases, groups, meta = check(prior, "7b")
    folder = root / "7b/frames"
    if save:
        folder.mkdir(parents=True)
    tasks = {}
    assignments = {}
    for uid, c in cases.items():
        z = trace["rows"][uid]
        assert z["uid"] == uid and z["n"] == c["n"]
        ref = np.load(prior / "readouts" / (uid + ".npy"), allow_pickle=False)[
            c["arms"]["EN"]
        ]
        rec = make_case(c)
        if not tasks:
            tag = "anchor_" + uid
            tasks[tag] = dict(rec, archived={a: c["archived"]["E" + a] for a in "NB"})
            if save:
                np.save(folder / (tag + ".npy"), ref, allow_pickle=False)
            else:
                assert np.array_equal(
                    np.load(folder / (tag + ".npy"), allow_pickle=False), ref
                )
        chosen = {}
        assignments[uid] = {}
        for key, tag in MODES.items():
            path = src / tag / (uid + ".npy")
            img = validate(z[tag], ref, path, key == "P")
            name = None
            if z[tag]["changed"]:
                for old, arr in chosen.items():
                    if np.array_equal(arr, img):
                        name = old
                        break
                if name is None:
                    name = key + "_" + uid
                    tasks[name] = rec
                    chosen[name] = img
                    link = folder / (name + ".npy")
                    if save:
                        link.symlink_to(path.resolve(strict=True))
                    assert link.resolve(strict=True) == path.resolve(strict=True)
            assignments[uid][key] = name
    assert len(assignments) == len(trace["rows"]) == 700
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
