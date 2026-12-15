"""A single last-frame substitution links exact and approximate early retention."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_capacity_order import check
from script.run_twin_capacity_order import (
    ARMS,
    LEASE,
    freeze,
    orders,
    pilot,
    read,
    reader,
    write,
)

DESIGN = "b16651b63d7ab0952f6ce00cc05d91a9a10d04b8a3ee9c27dc99530fae933895"
ENTRY = "script/run_twin_last.py"
ALL = ARMS + ["MN", "MB"]


def bridge(e, a):
    if (
        len(e) != 8
        or len(a) != 8
        or e != sorted(set(e))
        or a != sorted(set(a))
        or e[0] != a[0]
        or a[-1] <= e[-1]
    ):
        raise ValueError("invalid endpoints")
    mid = orders(e[:7] + a[-1:])
    return {"MN": mid["N"], "MB": mid["B"]}


def data(root, mode):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "design.json") == spec["sha"]
    rep = src / (mode + "_report.json")
    report = read(rep)
    assert report["complete"] and report["design"] == spec["sha"]
    cases, groups, meta = check(src, mode)
    results = {}
    for uid, c in cases.items():
        saved = read(src / mode / "shards/s0" / (uid + ".json"))
        assert list(saved) == ARMS
        views = c["arms"]
        idx = views | bridge(views["EN"], views["AN"])
        if idx["MN"] == idx["AN"]:
            assert idx["MB"] == idx["AB"]
            saved.update(MN=saved["AN"], MB=saved["AB"])
        results[uid] = dict(
            c,
            arms=idx,
            clock={k: sorted(v) for k, v in idx.items()},
            untimed=ALL,
            archived=saved,
        )
    return src, reader.sha(rep), results, groups, meta


def prepare(root, mode):
    src, digest, cases, groups, _ = data(root, mode)
    d = root / mode
    (d / "frames").mkdir(parents=True)
    for uid in cases:
        name = uid + ".npy"
        (d / "frames" / name).symlink_to((src / "readouts" / name).resolve(strict=True))
    write(d / "cases.json", cases)
    write(d / "groups.json", groups)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": mode,
            "lease": LEASE[mode],
            "model": str(reader.MODEL_7B if mode == "7b" else reader.MODEL),
            "questions": 700,
            "parent": digest,
        },
    )
    freeze(d, design=DESIGN)
    print(
        mode,
        len(cases),
        sum(len(c["archived"]) == 6 for c in cases.values()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"])
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        assert a.mode
        prepare(d, a.mode)
    else:
        cfg = read(d / "protocol.json")
        mode = cfg["size"]
        assert cfg["model"] == str(reader.MODEL_7B if mode == "7b" else reader.MODEL)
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
            pilot.work(d, ALL, large=mode == "32b")
