"""Complete the per-image LVBench CLIP archive without recomputing admitted keys."""

import argparse, sys, os, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_merge_inputs import (
    CLIP,
    freeze,
    read,
    reader,
    tape,
    write,
    HEADER,
    decode,
    quantize,
)
from script_core.stream_merge import admit

DESIGN = "94f39fe6e076ba77ef382555b66926a8b829893bd798f1c6b1427868845bcc1b"
ENTRY = "script/cache_lv_continuous.py"


def prepare(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    d = root / "gpu"
    (d / "tapes").mkdir(parents=True)
    (d / "base").mkdir()
    assert reader.sha(src / "routes.json") == cfg["routes_sha"]
    assert reader.sha(src / "gpu/protocol.json") == cfg["protocol_sha"]
    streams = read(src / "gpu/protocol.json")["streams"]
    routes = read(src / "routes.json")
    assert len(streams) == 83 and sum(s["n"] for s in streams.values()) == 340416
    for k, s in streams.items():
        p = src / "gpu/tapes" / k
        f = src / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(p) == s["sha"] and reader.sha(f) == routes[k]["inputs"]
        (d / "tapes" / k).symlink_to(p.resolve())
        with np.load(f) as z:
            assert np.array_equal(
                z["idx"], np.flatnonzero([admit(i) for i in range(s["n"])])
            )
            np.savez(d / "base" / f.name, idx=z["idx"], keys=z["keys"], ts=z["ts"])
    write(d / "protocol.json", dict(streams=streams, lease=5120, clip=str(CLIP)))
    freeze(d, design=DESIGN)
    print("ready", flush=True)


def fill(stream, base, n, encode):
    idx, ts, keys = base
    assert keys.shape == (len(idx), 768) and keys.dtype == np.int8
    result = np.empty((n, 768), dtype=np.int8)
    stamps = np.empty(n, dtype=np.int64)
    batch = []

    def flush():
        if not batch:
            return
        ids, pixels = zip(*batch)
        features = encode(list(pixels))
        assert features.shape == (len(ids), 768) and features.dtype == np.int8
        result[list(ids)] = features
        batch.clear()

    j = count = 0
    for i, p in enumerate(tape(stream)):
        if i >= n or not p:
            raise ValueError("invalid tape")
        t, size = HEADER.unpack_from(p)
        if len(p) != 8 + size or (i and t <= stamps[i - 1]):
            raise ValueError("bad packet")
        stamps[i] = t
        if admit(i):
            assert idx[j] == i and ts[j] == t
            result[i] = keys[j]
            j += 1
        else:
            batch.append((i, decode(p[8:])))
            if len(batch) == 32:
                flush()
        count += 1
    flush()
    assert j == len(idx) and count == n and np.array_equal(result[idx], keys)
    assert np.all(np.max(np.abs(result.astype(np.int16)), axis=1) == 127)
    return stamps, result, n - j


def work(d):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = (
        CLIPModel.from_pretrained(
            CLIP, torch_dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(CLIP, local_files_only=True, use_fast=False)
    out = d / "shards/s0"
    out.mkdir(parents=True)
    seconds = 0.0

    def encode(images):
        nonlocal seconds
        x = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=model.dtype
        )
        torch.cuda.synchronize()
        start = time.monotonic()
        y = model.get_image_features(pixel_values=x).cpu().numpy()
        seconds += time.monotonic() - start
        return np.stack([quantize(v) for v in y])

    calls = total = 0
    hashes = {}
    start = time.monotonic()
    with torch.inference_mode():
        for k, v in read(d / "protocol.json")["streams"].items():
            with np.load(d / "base" / (k + ".npz")) as z:
                base = z["idx"], z["ts"], z["keys"]
            with (d / "tapes" / k).open("rb") as stream:
                stamps, keys, m = fill(stream, base, v["n"], encode)
            f = out / (k + ".npz")
            np.savez(f, ts=stamps, keys=keys)
            hashes[k] = reader.sha(f)
            write(out / "hashes.json", hashes)
            calls += m
            total += len(stamps)
            write(
                out / "progress.json",
                dict(
                    at=reader.now(),
                    completed=len(hashes),
                    planned=83,
                    calls=calls,
                    arrivals=total,
                    elapsed=time.monotonic() - start,
                    forward_and_transfer=seconds,
                    peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                ),
            )
            print(k, len(hashes), calls, flush=True)
    assert len(hashes) == 83 and total == 340416 and calls == 277174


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
        globals()[a.cmd](d)
