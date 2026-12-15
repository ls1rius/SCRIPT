"""Verify credit writers with raw 1 Hz packets, online CLIP, no admission side files."""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.replay_prefix_credits import ARMS, DESIGN, CreditBank, read, reader, write
from script.run_adaptive_quality import freeze, tape


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    base = (ROOT / read(root / "design.json")["source"]).resolve()
    rec = read(root / "replay.json")["records"]
    out = root / "live"
    out.mkdir()
    (out / "prior.npy").symlink_to(base / "prior.npy")
    cases = {}
    for g in sorted(base.glob("gpu-*")):
        p = read(g / "protocol.json")
        k = min(p["cases"], key=lambda k, p=p: p["cases"][k]["n"])
        cases[k] = {**p["cases"][k], "expect": rec[k]}
    assert len(cases) == 4
    write(out / "protocol.json", {"clip": p["clip"], "cases": cases})
    freeze(out, design=DESIGN)


def work(out):
    assert ROOT == out / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(out)
    import numpy as np
    import torch
    from transformers import CLIPModel, CLIPProcessor

    p = read(out / "protocol.json")
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    model = (
        CLIPModel.from_pretrained(p["clip"], dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        p["clip"], local_files_only=True, use_fast=False
    )
    prior = np.load(out / "prior.npy")
    count = 0

    def encode(image):
        nonlocal count
        pixels = proc(images=[image], return_tensors="pt").pixel_values.to(
            "cuda", dtype=model.dtype
        )
        count += 1
        return model.get_image_features(pixel_values=pixels)[0].cpu().numpy()

    rec = {}
    with torch.inference_mode():
        for k, c in p["cases"].items():
            path = Path(c["path"])
            assert reader.sha(path) == c["sha"]
            for a in ARMS:
                before = count
                x = CreditBank(prior if a == "target" else None)
                peak = 0
                start = time.monotonic()
                with path.open("rb") as f:
                    for i, packet in enumerate(tape(f), 1):
                        x.push(packet, encode)
                        peak = max(peak, x.size)
                        if i % 300 == 0:
                            x = CreditBank.restore(x.dump(), x.prior)
                sec = time.monotonic() - start
                dest = folder / (k + "." + a)
                dest.write_bytes(x.dump())
                exp = c["expect"]
                assert (
                    count - before == exp["calls"]
                    and x.n == c["n"]
                    and peak == exp[a]["peak"]
                    and reader.sha(dest) == exp[a]["sha"]
                )
                rec[k + "/" + a] = {
                    "n": x.n,
                    "calls": count - before,
                    "peak": peak,
                    "sha": reader.sha(dest),
                    "seconds": sec,
                }
                write(
                    folder / "progress.json",
                    {
                        "at": reader.now(),
                        "planned": 8,
                        "completed": len(rec),
                        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                    },
                )
    write(
        folder / "checked.json", {"at": reader.now(), "complete": True, "records": rec}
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
        reader.ENTRY = "script/check_prefix_live.py"
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
