"""Reuse single image CLIP extraction on verified 3 Hz tapes."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_merge_inputs import freeze, read, reader, write, work
from script.run_nlq_transfer import cohort

DESIGN = "ddd1394891ace2f5cf69365f62ae6cbd24fe4d711d90f07e2dc0e85e07668c6c"
ENTRY = "script/cache_evicted_nlq.py"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    cases, items, hashes, plan = cohort(src)
    assert reader.sha(ROOT / plan["input"] / "matches.json") == cfg["matches"]
    assert reader.sha(src / "captures.json") == cfg["captures"]
    return src, cases, items, hashes


def prepare(root):
    src, cases, _, hashes = inputs(root)
    d = root / "gpu"
    (d / "tapes").mkdir(parents=True)
    qs = {}
    for m in read(src / "captures.json"):
        k = m["key"]
        p = src / (k + ".tape")
        assert reader.sha(p) == m["sha"] and hashes[k] == m["source"] and m["n"] == 540
        (d / "tapes" / k).symlink_to(p.resolve())
        qs[k] = {u: v["stem"] for u, v in cases[k]["asks"].items()}
    assert len(qs) == 101 and sum(map(len, qs.values())) == 444
    write(d / "queries.json", qs)
    write(d / "protocol.json", dict(lease=5120, clips=101, questions=444))
    freeze(d, design=DESIGN)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "supervise":
        assert a.gpu
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        prepare(d) if a.cmd == "prepare" else work(d, planned=101, expected=39390)
