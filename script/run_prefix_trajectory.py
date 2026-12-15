"""Observe solo semantic retrieval at every change between two delayed queries."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import (
    HEADER,
    LIMIT,
    PooledKey8,
    freeze,
    read,
    reader,
    tape,
    write,
)

ENTRY = "script/run_prefix_trajectory.py"
DESIGN = "62d0e037af2c4c7b7ac457c9c15660fd764bbb2801d69f3da849a7f04fc76acb"


def prepare(out, src):
    reader.clean.verify(src)
    assert read(src / "report.json")["endpoint_changes"] == 0
    cases = read(src / "cases.json")
    out.mkdir()
    (out / "tapes").mkdir()
    for k, c in cases.items():
        (out / "tapes" / k).symlink_to((src / "tapes" / k).resolve())
        c["stems"] = {u: c["stems"][u] for u in c["early"]}
    write(out / "cases.json", cases)
    write(
        out / "protocol.json",
        {
            "src": str(src),
            "clip": read(src / "protocol.json")["clip"],
            "at": reader.now(),
        },
    )
    freeze(out, design=DESIGN)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    path = read(out / "protocol.json")["clip"]
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    def submit(stem):
        tok = proc(
            text=[stem],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        return F.normalize(net.get_text_features(**tok).float())

    cases = read(out / "cases.json")
    with torch.inference_mode():
        for i, (k, c) in enumerate(cases.items(), 1):
            d = folder / k
            d.mkdir()
            x = PooledKey8()
            peak = 0
            endpoints = {}
            clients = {}
            events = {u: [] for u in c["early"]}
            hashes = {}
            with (out / "tapes" / k).open("rb") as f:
                for packet in tape(f):
                    if packet is not None:
                        assert HEADER.unpack_from(packet)[0] // 1000 == x.n
                    x.push(packet, encode)
                    peak = max(peak, x.size)
                    active = [
                        u
                        for u, start in c["early"].items()
                        if start <= x.n <= start + 570
                    ]
                    boundary = any(
                        x.n in (c["early"][u], c["early"][u] + 570) for u in active
                    )
                    if not active or (packet is None and not boundary):
                        continue
                    x.flush(encode)
                    peak = max(peak, x.size)
                    if boundary:
                        endpoints[str(x.n)] = hashlib.sha256(x.dump()).hexdigest()
                    stamps = np.array(
                        [HEADER.unpack_from(v)[0] for v in x.entries.values()],
                        dtype=np.int64,
                    )
                    keys = F.normalize(
                        torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32)
                    )
                    for u in active:
                        if x.n == c["early"][u]:
                            clients[u] = submit(c["stems"][u])
                        sim = (clients[u] @ keys.T).cpu().numpy()[0]
                        events[u].append((x.n, stamps, sim))
                        if x.n == c["early"][u] + 570:
                            del clients[u]
            assert not clients and x.n == c["n"] and peak <= LIMIT
            for u, rows in events.items():
                counts, times, scores = zip(*rows)
                dest = d / (u + ".npz")
                np.savez_compressed(dest, counts=counts, stamps=times, scores=scores)
                hashes[dest.name] = reader.sha(dest)
            write(
                folder / (k + ".json"),
                {"peak": peak, "hashes": hashes, "states": endpoints},
            )
            write(
                folder / "progress.json",
                {
                    "completed": i,
                    "planned": len(cases),
                    "at": reader.now(),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.src.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
