"""Replay the two FIFO policies with bounded deferred CLIP work."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_recent_video import DESIGN as ORIG
from script.run_recent_video import (
    HEADER,
    LIMIT,
    freeze,
    read,
    reader,
    tape,
    top16,
    write,
)
from script_core.recent_defer import DeferredRecent

DESIGN = "6c7a92177fba55d711beb209d9755ee34826b895fd16a0f5be67a97fe4b1b2cd"
CAPS = {8: 12, 32: 32}
ENTRY = "script/run_recent_defer.py"


def prepare(root, base):
    assert (
        reader.sha(base / "design.json") == ORIG
        and reader.sha(root / "design.json") == DESIGN
    )
    caps = read(root / "caps.json")["results"]
    for w, cap in CAPS.items():
        src = base / f"gpu-{w}"
        reader.clean.verify(src)
        out = root / f"gpu-{w}"
        out.mkdir()
        (out / "tapes").mkdir()
        cases = read(src / "cases.json")
        for k in cases:
            (out / "tapes" / k).symlink_to((src / "tapes" / k).resolve())
        p = read(src / "protocol.json")
        assert p["reserve"] == w
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "reserve": w,
                "cap": cap,
                "clip": p["clip"],
                "baseline": str(src),
            },
        )
        write(out / "cases.json", cases)
        write(
            out / "expected.json",
            {k: caps[str(w)]["rows"][k][f"longest_{cap}"] for k in cases},
        )
        freeze(out, design=DESIGN)


def work(out, phases=(("E30", 0), ("L600", 570))):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    p = read(out / "protocol.json")
    w, cap, path = p["reserve"], p["cap"], p["clip"]
    assert CAPS[w] == cap
    policy = p.get("policy", "longest")
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def submit(stem):
        tok = proc(
            text=[stem],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        return F.normalize(net.get_text_features(**tok).float())

    encoded = 0

    def encode(images):
        nonlocal encoded
        assert len(images) == 4
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        encoded += len(images)
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    cases = read(out / "cases.json")
    with torch.inference_mode():
        for i, (k, c) in enumerate(cases.items(), 1):
            x = DeferredRecent(w, policy, cap)
            events = {c["n"]: []}
            for u, q in c["asks"].items():
                for a, delay in phases:
                    events.setdefault(q["start"] + delay, []).append((u, a))
            d = folder / k
            d.mkdir()
            rows = {u: {} for u in c["asks"]}
            encoded = peak = backlog = skips = done = calls = 0
            reads = []
            with (out / "tapes" / k).open("rb") as stream:
                for packet in tape(stream):
                    batches, lost = x.push(packet, encode)
                    calls += len(batches)
                    done += sum(batches)
                    skips += lost
                    peak = max(peak, x.size)
                    backlog = max(backlog, len(x.pending))
                    if x.n % 500 == 0 or x.n in events:
                        raw = x.dump()
                        x = DeferredRecent.restore(raw, w, policy, cap)
                        assert x.dump() == raw and len(raw) <= LIMIT
                    if x.n % 500 == 0:
                        write(
                            folder / "progress.json",
                            {
                                "at": reader.now(),
                                "completed": i - 1,
                                "planned": len(cases),
                                "video": k,
                                "arrivals": x.n,
                                "length": c["n"],
                                "inputs": encoded,
                            },
                        )
                    if x.n not in events:
                        continue
                    groups = x.finish(encode)
                    done += sum(groups)
                    reads.append(len(groups))
                    peak = max(peak, x.size)
                    (d / f"{x.n}.bin").write_bytes(x.dump())
                    keys = F.normalize(
                        torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32)
                    )
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in x.entries.values()
                    ]
                    for u, a in events[x.n]:
                        scores = (
                            (submit(c["asks"][u]["stem"]) @ keys.T).cpu().numpy()[0]
                        )
                        assert np.isfinite(scores).all()
                        rows[u][a] = {
                            "n": x.n,
                            "times": top16(times, scores, range(192)),
                            "scores": scores.tolist(),
                        }
            assert (
                x.n == c["n"] == done + skips
                and peak <= LIMIT
                and max(reads) <= cap // 4
            )
            assert encoded == 4 * (calls + sum(reads))
            result = {
                "peak": peak,
                "backlog": backlog,
                "query_batches": reads,
                "totals": {
                    "encoded": done,
                    "inputs": encoded,
                    "skipped": skips,
                    "write_batches": calls,
                    "read_batches": sum(reads),
                },
            }
            write(
                folder / (k + ".json"),
                {
                    "rows": rows,
                    "measurement": result,
                    "hashes": {f.name: reader.sha(f) for f in d.iterdir()},
                },
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": i,
                    "planned": len(cases),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve())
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
