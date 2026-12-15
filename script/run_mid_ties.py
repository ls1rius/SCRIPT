"""Recover omitted 7B FP32 projections just for tied archived choices."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_equal_ties import tied
from script.run_mid_capacity import LEASE, freeze, joined, read, reader, work, write

DESIGN = "0dfd4750da0e135c481d50a0e48354c1cd05ab558eb7b29ffca08f0c1ea52918"
ENTRY = "script/run_mid_ties.py"
OLD = ("matched", "small", "rotated")


def original(refs, u):
    small, match = refs
    x = read(small / "shards/s0" / (u + ".json"))
    y = read(match / "shards/s0" / (u + ".json"))
    return {"matched": y["natural"], "small": x["small"], "rotated": x["rotated"]}


def build(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    mid = ROOT / spec["source"]
    assert reader.sha(mid / "report.json") == spec["sha"]
    parts, links = joined(mid)
    banks = {}
    tasks = {}
    first = None
    gates = 0
    for _, old in parts:
        for k, qs in read(old / "queries.json").items():
            for u, q in qs.items():
                saved = original(links[k], u)
                views = {}
                for m in OLD:
                    a = saved[m]
                    assert a["presentation"] == q["views"][m] and a["untimed"]
                    if len(tied(a["raw"])) > 1:
                        views[m] = a["presentation"]
                if not views:
                    continue
                if first is None:
                    ref = saved["matched"]
                    first = {"uid": u, "raw": ref["raw"], "times": ref["presentation"]}
                    gates = int("matched" not in views)
                    views = {"matched": ref["presentation"], **views}
                tasks.setdefault(k, {})[u] = {"prompt": q["prompt"], "views": views}
                banks[k] = (old / "banks" / k).resolve()
    assert (
        sum(len(q["views"]) for g in tasks.values() for q in g.values()) == 255 + gates
    )
    return mid, parts, links, tasks, banks, first


def prepare(root):
    _, _, _, tasks, banks, first = build(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, v in banks.items():
        (d / "banks" / k).symlink_to(v)
    write(d / "queries.json", tasks)
    write(d / "reference.json", first)
    n = sum(map(len, tasks.values()))
    write(
        d / "protocol.json",
        {
            "size": "7b",
            "lease": LEASE["7b"],
            "model": str(reader.MODEL_7B),
            "at": reader.now(),
            "questions": n,
        },
    )
    freeze(d, design=DESIGN)
    print(n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    else:
        assert reader.sha(root / "design.json") == DESIGN
        cfg = read(root / "protocol.json")
        size = cfg["size"]
        if a.cmd == "supervise":
            assert a.gpu
            reader.GPU_COUNT = 1
            reader.ROOT = root / "runtime"
            reader.ENTRY = ENTRY
            reader.LEASE_MIB = LEASE[size]
            reader.supervise(root, list(a.gpu))
        else:
            if size == "7b":
                reader.MODEL = reader.MODEL_7B
            assert str(reader.MODEL) == cfg["model"]
            work(
                root,
                per_gpu="18GiB" if size == "7b" else "69GiB",
                reference=read(root / "reference.json"),
            )
