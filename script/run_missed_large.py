"""Cross-reader replication of the paired single-frame intervention."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_missed_evidence import LEASE, archive, freeze, read, reader, work, write
from script.run_missed_evidence import inputs as small_inputs

DESIGN = "6b270b659209d4aa55245355426028040c6aa796f9aeec9e2bc519beac0a9d50"
ENTRY = "script/run_missed_large.py"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    small = ROOT / cfg["source"]
    assert (
        reader.sha(small / "design.json") == cfg["design"]
        and reader.sha(small / "report.json") == cfg["report"]
    )
    assert read(small / "report.json")["passed"]
    assert reader.sha(small / "7b/frozen_hashes.json") == cfg["frozen"]
    reader.clean.verify(small / "7b")
    jobs, banks, selection, _ = small_inputs(small)
    assert jobs == read(small / "7b/queries.json") and selection == read(
        small / "7b/selection.json"
    )
    parent = ROOT / read(small / "design.json")["source"]
    d = parent / "32b"
    assert reader.sha(d / "frozen_hashes.json") == cfg["parent_frozen"]
    reader.clean.verify(d)
    anchors = read(d / "anchors.json")
    control = read(d / "queries.json")
    for name, group in jobs.items():
        if name.endswith("_control"):
            jobs[name] = control[name]
            assert banks[name] == (d / "banks" / name).resolve(strict=True)
            continue
        for u, z in group.items():
            k = selection[u]["key"]
            assert banks[name] == (d / "banks" / ("index_N_" + k)).resolve(strict=True)
            assert control["index_N_" + k]["KN_" + u] == {
                "prompt": z["prompt"],
                "views": {"read": z["views"]["base"]},
            }
            del z["views"]["base"]
    assert sum(len(q["views"]) for g in jobs.values() for q in g.values()) == 594
    return jobs, banks, selection, anchors, small, parent


def prepare(root):
    jobs, banks, selection, anchors, _, _ = inputs(root)
    d = root / "32b"
    (d / "banks").mkdir(parents=True)
    for k, path in banks.items():
        (d / "banks" / k).symlink_to(path)
    for tag, z in (("anchors", anchors), ("queries", jobs), ("selection", selection)):
        write(d / (tag + ".json"), z)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "32b",
            "lease": LEASE["32b"],
            "questions": 298,
            "model": str(reader.MODEL),
        },
    )
    freeze(d, design=DESIGN)
    print("prepared", len(selection), flush=True)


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
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["32b"]
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="69GiB",
            archive_loader=archive,
            reference=read(d / "anchors.json")["mid"],
        )
