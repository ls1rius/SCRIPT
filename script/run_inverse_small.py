"""Score the same inverse readouts with 7B and independent 7B archive anchors."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_inverse_donor import LEASE, archive, freeze, read, reader, work, write
from script.run_inverse_donor import inputs as parent

DESIGN = "01e0d2c07ac721a7ff719ce9ff0814832d5850b8c5b0e5f77c11812b6088ef02"
ENTRY = "script/run_inverse_small.py"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    src = ROOT / plan["source"]
    assert reader.sha(src / "design.json") == plan["design_sha"]
    eq, jobs, banks, anchors = parent(src)
    assert (
        eq == ROOT / plan["baseline"]
        and reader.sha(eq / "7b_report.json") == plan["sha"]
    )
    d = src / "32b"
    reader.clean.verify(d)
    assert read(d / "queries.json") == jobs and read(d / "anchors.json") == anchors
    mid = ROOT / read(eq / "design.json")["mid"]
    for i in range(2):
        for arm, base in (("mid", mid), ("compact", eq)):
            p = base / f"7b-{i}"
            reader.clean.verify(p)
            q = read(p / "queries.json")
            assert q == read(base / f"32b-{i}" / "queries.json")
            if i == 0:
                query = jobs[arm + "_control"][arm + "_anchor"]
                matches = [
                    u
                    for k, g in q.items()
                    if k != "_control64"
                    for u, v in g.items()
                    if v["prompt"] == query["prompt"]
                    and v["views"][arm] == anchors[arm]["times"]
                ]
                assert len(matches) == 1
                v = read(p / "shards/s0" / (matches[0] + ".json"))[arm]
                assert v["presentation"] == anchors[arm]["times"]
                anchors[arm]["raw"] = v["raw"]
    return eq, jobs, banks, anchors


def prepare(root):
    _, jobs, banks, anchors = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (d / "banks" / k).symlink_to(p)
    write(d / "anchors.json", anchors)
    write(d / "queries.json", jobs)
    write(
        d / "protocol.json",
        {
            "size": "7b",
            "questions": 2550,
            "lease": LEASE["7b"],
            "model": str(reader.MODEL_7B),
            "at": reader.now(),
        },
    )
    freeze(d, design=DESIGN)
    print("prepared", len(jobs), sum(map(len, jobs.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(root)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.supervise(root, list(a.gpu))
    else:
        assert read(root / "protocol.json")["model"] == str(reader.MODEL_7B)
        reader.MODEL = reader.MODEL_7B
        work(
            root,
            per_gpu="18GiB",
            archive_loader=archive,
            reference=read(root / "anchors.json")["mid"],
        )
