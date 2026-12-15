"""Stream the original dyadic admissions and audit every surviving key before QA."""

import argparse
import heapq
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_double_grid import (
    HEADER,
    Key8,
    freeze,
    read,
    reader,
    spread,
    tape,
    write,
)
from script_core.nested_memory import rank
from script_core.packet_key8 import decode, quantize

ENTRY = "script/run_adaptive_quality.py"
DESIGN = "eb85a64605e81ec9510049661eaafbb8e4e811a305ac033f4c68ae2d6780f9ea"


def arrivals(path, n):
    heap = []
    with path.open("rb") as f:
        for i, p in enumerate(tape(f)):
            assert p and HEADER.unpack_from(p)[0] // 1000 == i
            r = -rank(i)
            if len(heap) < 192:
                heapq.heappush(heap, r)
            elif r > heap[0]:
                heapq.heapreplace(heap, r)
            else:
                continue
            yield i, p
        assert i + 1 == n


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    prior = ROOT / spec["prior"]
    meta = read(prior / "prior.json")
    assert (
        reader.sha(prior / "features.npy") == spec["prior_sha"] == meta["feature_sha"]
    )
    x = np.load(prior / "features.npy")
    assert x.shape == (275, 768) and np.isfinite(x).all()
    dev = read(Path(meta["source"]) / "dev/cases.json")
    assert [u for qs in dev.values() for u in qs] == meta["ids"]
    src = ROOT / spec["source"]
    np.save(root / "prior.npy", x.mean(0, dtype=np.float64).astype("float32"))
    for i in range(4):
        g = src / f"gpu-{i}"
        reader.clean.verify(g)
        p = read(g / "protocol.json")
        assert not set(p["cases"]) & set(dev)
        assert not {u for qs in read(g / "queries.json").values() for u in qs} & set(
            meta["ids"]
        )
        out = root / g.name
        out.mkdir()
        write(out / "protocol.json", p)
        freeze(out, design=DESIGN)


def work(out):
    assert ROOT == out / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(out)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    spec = read(out / "protocol.json")
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    model = (
        CLIPModel.from_pretrained(
            spec["clip"], dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        spec["clip"], local_files_only=True, use_fast=False
    )
    cases = spec["cases"]
    calls = 0
    with torch.inference_mode():
        for j, (k, c) in enumerate(cases.items(), 1):
            path = Path(c["path"])
            old = Path(spec["source"]) / (k + ".key8")
            assert reader.sha(path) == c["sha"] and reader.sha(old) == c["old"]
            b = Key8.restore(old.read_bytes())
            final = set(spread(c["n"], 192))
            keys = []
            ids = []
            keep = []
            for i, p in arrivals(path, c["n"]):
                pixels = proc(
                    images=[decode(p[8:])], return_tensors="pt"
                ).pixel_values.to("cuda", dtype=model.dtype)
                key = quantize(
                    model.get_image_features(pixel_values=pixels)[0].cpu().numpy()
                )
                keys.append(key)
                ids.append(i)
                if i in final:
                    assert b.times()[len(keep)] == HEADER.unpack_from(p)[0] / 1000
                    keep.append(key)
            assert np.array_equal(keep, b.matrix())
            dest = folder / (k + ".npz")
            np.savez(dest, ids=np.array(ids), keys=np.array(keys))
            calls += len(ids)
            write(
                folder / (k + ".json"),
                {"sha": reader.sha(dest), "n": b.n, "calls": len(ids)},
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": j,
                    "planned": len(cases),
                    "calls": calls,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
