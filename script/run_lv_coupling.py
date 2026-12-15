"""Long-video transfer of matched slot marginals using closed K banks."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_index_route import DESIGN as PRIOR
from script.run_index_route import (
    LEASE,
    Key8,
    archive,
    freeze,
    read,
    reader,
    work,
    write,
)
from script_core.frame_coupling import coupling

DESIGN = "ad27d7fb1a80bb9a4d8ca0985e4bc73585c042fc2e79974626903ecd47c91c92"
ENTRY = "script/run_lv_coupling.py"


def inputs(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "design.json") == PRIOR
    spec = read(src / "design.json")
    idx = ROOT / spec["index"] / "gpu/shards/s0"
    assert reader.sha(idx / "builds.json") == spec["index_sha"]
    group = read(src / "7b/routes.json")
    assert group == read(src / "32b/routes.json")
    jobs = {}
    banks = {}
    reference = None
    candidates = {}
    for k, meta in read(idx / "builds.json").items():
        name = "index_" + k
        path = idx / (k + ".key8")
        assert reader.sha(path) == meta["sha"]
        b = Key8.restore(path.read_bytes())
        t = b.times()
        pixels = np.stack([np.asarray(b.image(i)) for i in range(192)])
        q = read(idx / (k + ".json"))
        assert t == q["times"]
        for u, values in zip(q["uids"], q["key8"], strict=True):
            c = group[u]
            assert c["key"] == k and len(values) == 192 and np.isfinite(values).all()
            if c["clock"]:
                continue
            order = sorted(range(192), key=lambda i: (-values[i], i))
            original = [t[i] for i in sorted(order[:16])]
            assert original == c["routed"]["K"]
            block = jobs.setdefault(name, {})
            banks[name] = path
            if reference is None:
                gate = read(src / "7b/shards/s0" / ("KN_" + u + ".json"))["read"]
                assert gate["presentation"] == original
                reference = {"times": original, "raw": gate["raw"], "uid": "anchor"}
                block["anchor"] = {
                    "prompt": c["prompt"],
                    "views": {"matched": original},
                }
            coords = sorted(order[:32])
            short = [t[i] for i in coords]
            assignments = coupling(pixels[coords], range(32))
            views = {a: [short[j] for j in sel] for a, sel in assignments.items()}
            block[u] = {"prompt": c["prompt"], "views": views}
            assert u not in candidates
            candidates[u] = {"key": k, "short": short, "base": original}
    assert len(candidates) == 1096 and sum(map(len, jobs.values())) == 1097
    return jobs, banks, candidates, reference


def prepare(root):
    jobs, banks, candidates, reference = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (d / "banks" / k).symlink_to(p.resolve(strict=True))
    for f, o in [
        ("queries", jobs),
        ("candidates", candidates),
        ("reference", reference),
    ]:
        write(d / (f + ".json"), o)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "questions": 1097,
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("ready", len(candidates), flush=True)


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
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            reference=read(d / "reference.json"),
            archive_loader=archive,
        )
