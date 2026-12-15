"""Strict audit of one-pass, query-blind writing on complete 1 Hz streams."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import CLIP, Key8, freeze, read, reader, tape, write
from script_core.packet_key8 import ROOM, SMALL
from script_core.sealed_index import HEADER

DESIGN = "8982fd9efbc92f58998daf2b88ca3d5eb37fda04d69de282659cae020307c7ec"
ENTRY = "script/run_key8_full.py"
LEASE = 5120


def prepare(root):
    cfg = read(root / "design.json")
    ref = ROOT / cfg["reference"]
    assert reader.sha(ref / "builds.json") == cfg["sha"]
    builds = read(ref / "builds.json")
    d = root / "gpu"
    (d / "tapes").mkdir(parents=True)
    records = {}
    for short in cfg["sources"]:
        for f in sorted(
            (ROOT / "workdirs" / ("online-" + short + "-20261213-r1")).glob("*.tape")
        ):
            k = f.stem
            meta = read(f.with_suffix(".capture.json"))
            assert k == meta["key"] and k not in records and meta["n"] == builds[k]["n"]
            assert reader.sha(f) == meta["sha"]
            (d / "tapes" / k).symlink_to(f.resolve())
            records[k] = {"n": meta["n"], "sha": meta["sha"]}
    assert records.keys() == builds.keys() and len(records) == 83
    write(d / "protocol.json", {"clip": str(CLIP), "lease": LEASE, "streams": records})
    freeze(d, design=DESIGN)


def replay(stream, encode, log):
    state = Key8()
    last = -1
    accepted = checks = 0
    for i, p in enumerate(tape(stream), 1):
        if p is None:
            raise ValueError("missing source packet")
        t, size = HEADER.unpack_from(p)
        if t <= last or len(p) != 8 + size:
            raise ValueError("invalid stream")
        last = t
        accepted += int(state.push(p, encode))
        if i in (1, 191, 192, 193) or not i % 300:
            state = Key8.restore(bytes(state.storage))
            checks += 1
            log(i)
        if not (state.n == i and len(state.storage) <= 2**20):
            raise ValueError("state budget")
    return state, accepted, checks


def work(d):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    z = read(d / "protocol.json")
    model = (
        CLIPModel.from_pretrained(
            z["clip"], torch_dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        z["clip"], local_files_only=True, use_fast=False
    )
    out = d / "shards/s0"
    out.mkdir(parents=True)
    results = {}
    calls = 0

    def encode(image):
        nonlocal calls
        x = proc(images=[image], return_tensors="pt").pixel_values.to(
            "cuda", dtype=model.dtype
        )
        calls += 1
        return model.get_image_features(pixel_values=x)[0].cpu().numpy()

    def log(i):
        write(
            out / "progress.json",
            {
                "at": reader.now(),
                "planned": 83,
                "completed": len(results),
                "current_n": i,
                "calls": calls,
                "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
            },
        )

    with torch.inference_mode():
        for k, meta in z["streams"].items():
            before = calls
            start = time.perf_counter()
            with (d / "tapes" / k).open("rb") as f:
                state, accepted, checks = replay(f, encode, log)
            elapsed = time.perf_counter() - start
            assert state.n == meta["n"] and calls - before == accepted
            dest = out / (k + ".key8")
            dest.write_bytes(state.storage)
            results[k] = {
                "n": state.n,
                "calls": accepted,
                "restores": checks,
                "seconds": elapsed,
                "size": len(state.storage),
                "sha": reader.sha(dest),
            }
            write(out / "replay.json", results)
            del state
            log(0)


def diff(a, b):
    x, y = map(Key8.restore, (a, b))
    mat = x.matrix().astype(int) - y.matrix().astype(int)
    return {
        "match": a == b,
        "time_match": x.n == y.n and x.times() == y.times(),
        "jpeg_mismatch": sum(
            a[j : j + ROOM] != b[j : j + ROOM] for j in range(4, len(a), SMALL)
        ),
        "keys_changed": int(np.any(mat != 0, axis=1).sum()),
        "max_abs": int(abs(mat).max()),
    }


def report(root):
    cfg = read(root / "design.json")
    ref = ROOT / cfg["reference"]
    d = root / "gpu"
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert reader.sha(ref / "builds.json") == cfg["sha"]
    builds = read(ref / "builds.json")
    out = d / "shards/s0"
    rows = read(out / "replay.json")
    assert builds.keys() == rows.keys() and len(rows) == 83
    for k, row in rows.items():
        orig = ref / (k + ".key8")
        p = out / orig.name
        assert reader.sha(orig) == builds[k]["sha"] and reader.sha(p) == row["sha"]
        row.update(diff(orig.read_bytes(), p.read_bytes()))
    totals = {
        n: sum(r[n] for r in rows.values())
        for n in (
            "n",
            "calls",
            "restores",
            "seconds",
            "match",
            "jpeg_mismatch",
            "keys_changed",
        )
    }
    assert totals["n"] == 340416 and totals["calls"] == 63242
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "passed": totals["match"] == 83,
            "design": DESIGN,
            "totals": totals,
            "gpu": read(out / "progress.json"),
            "rows": rows,
        },
    )
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "supervise":
        assert a.gpu
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        globals()[a.cmd](d)
