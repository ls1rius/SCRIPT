"""Test the selected in-bounds frames on two matched counterfactual backgrounds."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_mid_capacity import LEASE, freeze, joined, read, reader, work, write
from script_core.capacity_exchange import exchange

DESIGN = "23fd060c8f5ca4b61f80403fa771da560f94f65e2efbe5c88faa0112c3541e06"
ENTRY = "script/run_capacity_exchange.py"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    assert reader.sha(ROOT / plan["labels"]) == plan["labels_sha"]
    labels = {r["uid"]: r for r in read(ROOT / plan["labels"])["rows"]}
    mid = ROOT / plan["mid"]
    parts, links = joined(mid)
    banks = {}
    tasks = {}
    meta = {}
    for i, (chunk, d) in enumerate(parts):
        big = read(d / "queries.json")
        for size in LEASE:
            frozen = mid / f"{size}-{i}"
            reader.clean.verify(frozen)
            assert read(frozen / "queries.json") == chunk
        for key, qs in chunk.items():
            for u, q in qs.items():
                assert key == labels[u]["key"] and q["prompt"] == big[key][u]["prompt"]
                v = big[key][u]["views"]
                z = exchange(q["views"]["mid"], v["matched"], labels[u]["interval"])
                if z is None:
                    continue
                assert u not in meta
                views = {"matched": v["matched"]} if not meta else {}
                views.update(z.pop("views"))
                tasks.setdefault(key, {})[u] = {"prompt": q["prompt"], "views": views}
                banks[key] = (d / "banks" / key).resolve(strict=True)
                meta[u] = {"key": key, "part": i, "n": len(z["t"]), **z}
    assert (
        len(meta) == 183
        and sum(x["gain"] for x in meta.values()) == 131
        and sum(x["n"] == 1 for x in meta.values()) == 171
    )
    return banks, tasks, meta, links


def prepare(root):
    banks, tasks, meta, links = inputs(root)
    write(root / "selection.json", meta)
    first = next(iter(meta))
    v = meta[first]
    key = v["key"]
    big = (
        ROOT
        / read(ROOT / read(root / "design.json")["mid"] / "design.json")["scale"]
        / f"qa-{v['part']}"
    )
    for size, lease in LEASE.items():
        d = root / size
        (d / "banks").mkdir(parents=True)
        for k, path in banks.items():
            (d / "banks" / k).symlink_to(path)
        ref = read(
            (big if size == "32b" else links[key][1]) / "shards/s0" / (first + ".json")
        )["matched" if size == "32b" else "natural"]
        assert ref["presentation"] == tasks[key][first]["views"]["matched"]
        write(
            d / "reference.json",
            {"times": ref["presentation"], "uid": first, "raw": ref["raw"]},
        )
        write(d / "queries.json", tasks)
        write(
            d / "protocol.json",
            {
                "questions": len(meta),
                "at": reader.now(),
                "lease": lease,
                "size": size,
                "model": str(reader.MODEL if size == "32b" else reader.MODEL_7B),
            },
        )
        freeze(d, design=DESIGN)
        print(d, len(banks), len(meta), flush=True)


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
