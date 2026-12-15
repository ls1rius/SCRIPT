"""Two full-admission writers with an equal number of resident images."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_recent_video import DESIGN
from script.run_prefix_delay import (
    HEADER,
    LIMIT,
    freeze,
    read,
    reader,
    tape,
    top16,
    write,
)
from script_core.clock_query import target
from script_core.recent_key8 import RecentKey8

ENTRY = "script/run_recent_video.py"


def prepare(root, src):
    assert reader.sha(root / "design.json") == DESIGN
    reader.clean.verify(src)
    orig = read(src / "cases.json")
    cases = {}
    paths = {}
    for row in read(root / "captures.json"):
        k = row["key"]
        path = root / (k + ".tape")
        assert reader.sha(path) == row["sha"] and row["n"] == orig[k]["n"]
        paths[k] = path
        c = orig[k]
        # Keep the 12 videos even if a stream contains no eligible query.
        asks = {
            u: {"stem": c["stems"][u], "start": n}
            for u, n in c["early"].items()
            if target(c["stems"][u]) is None
        }
        cases[k] = {"n": row["n"], "asks": asks}
    assert (
        len(cases) == 12
        and sum(c["n"] for c in cases.values()) == 54198
        and sum(len(c["asks"]) for c in cases.values()) == 111
    )
    for w in (8, 32):
        out = root / f"gpu-{w}"
        out.mkdir()
        (out / "tapes").mkdir()
        for k, path in paths.items():
            (out / "tapes" / k).symlink_to(path)
        write(out / "cases.json", cases)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "src": str(src),
                "reserve": w,
                "clip": read(src / "protocol.json")["clip"],
            },
        )
        freeze(out, design=DESIGN)


def work(out, phases=(("E30", 0), ("L600", 570))):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    p = read(out / "protocol.json")
    path = p["clip"]
    w = p["reserve"]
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
            x = RecentKey8(w)
            events = {}
            for u, q in c["asks"].items():
                for a, delay in phases:
                    events.setdefault(q["start"] + delay, []).append((u, a))
            counts = {
                "peak": 0,
                "inputs": 0,
                "pressure": 0,
                "committed": 0,
                "read_committed": 0,
            }
            rows = {u: {} for u in c["asks"]}
            with (out / "tapes" / k).open("rb") as f:
                for packet in tape(f):
                    written, pressure = x.push(packet, encode)
                    counts["inputs"] += 4 * bool(written)
                    counts["committed"] += written
                    counts["pressure"] += int(pressure)
                    counts["peak"] = max(x.size, counts["peak"])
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
                            },
                        )
                    if x.n not in events and x.n != c["n"]:
                        continue
                    count = x.flush(encode)
                    counts["inputs"] += 4 * bool(count)
                    counts["read_committed"] += count
                    counts["committed"] += count
                    counts["peak"] = max(x.size, counts["peak"])
                    blob = x.dump()
                    x = RecentKey8.restore(blob, w)
                    (d / f"{x.n}.bin").write_bytes(blob)
                    keys = F.normalize(
                        torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32)
                    )
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in x.entries.values()
                    ]
                    for u, a in events.get(x.n, []):
                        scores = (
                            (submit(c["asks"][u]["stem"]) @ keys.T).cpu().numpy()[0]
                        )
                        assert np.isfinite(scores).all()
                        rows[u][a] = {
                            "n": x.n,
                            "times": top16(times, scores, range(192)),
                            "scores": scores.tolist(),
                        }
            assert counts["peak"] <= LIMIT and counts["committed"] == c["n"] == x.n
            write(
                folder / (k + ".json"),
                {
                    "rows": rows,
                    "counts": counts,
                    "hashes": {p.name: reader.sha(p) for p in d.iterdir()},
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
    p.add_argument("cmd", choices=["prepare", "work", "supervise"])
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
