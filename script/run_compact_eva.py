"""Change the encoder at query time on an identical compact archive."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_scale import freeze, read, reader, write
from script.run_long_reader import features
from script_core.capacity_curve import rotate, top16
from script_core.equal_bytes import load_small

DESIGN = "f924ceb8fd271af6d7d68c77ebdfe4411d76d222cf02e2c23abbefa800601fa4"
ENTRY = "script/run_compact_eva.py"
EVA = "/mnt/ssd2/hli/work/checkpoints/BAAI/EVA-CLIP-8B"
LEASE = 21504


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "report.json") == cfg["source_sha"]
    return src


def choices(k, queries, times, clip, eva):
    if len(times) != 192 or times != sorted(set(times)) or not np.isfinite(times).all():
        raise ValueError("incorrect archive")
    arms = {u: {} for u in queries}
    donors = rotate(k, list(queries))
    for tag, z in [("clip", clip), ("eva", eva)]:
        if np.shape(z) != (len(arms), 192) or not np.isfinite(z).all():
            raise ValueError("invalid scores")
        for u, row in zip(arms, z, strict=True):
            arms[u][tag] = top16(times, row, range(192))
        for u, v in donors.items():
            arms[u]["rot_" + tag] = arms[v][tag]
    return arms


def prepare(root):
    src = source(root)
    d = root / "encoder"
    (d / "banks").mkdir(parents=True)
    data = {}
    clips = set()
    for p in sorted(src.glob("part-*")):
        reader.clean.verify(p)
        clips.add(read(p / "protocol.json")["clip"])
        for k, qs in read(p / "queries.json").items():
            assert k not in data
            bank = (p / "data" / (k + ".small")).resolve()
            assert bank.stat().st_size == 1048516
            (d / "banks" / k).symlink_to(bank)
            stems = {u: q["query"] for u, q in qs.items()}
            assert all(
                q["prompt"].split("(A)")[0].strip() == q["query"] and q["query"]
                for q in qs.values()
            )
            data[k] = stems
    assert len(clips) == 1 and len(data) == 83 and sum(map(len, data.values())) == 1274
    write(d / "queries.json", data)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "eva": EVA,
            "clip": clips.pop(),
            "lease": LEASE,
            "videos": len(data),
        },
    )
    freeze(d, design=DESIGN)


def encode(images, queries, net, proc, tok, torch):
    vectors = []
    norm = torch.nn.functional.normalize
    with torch.inference_mode():
        for i in range(0, len(images), 16):
            x = proc(
                images=images[i : i + 16],
                return_tensors="pt",
                input_data_format="channels_last",
            ).pixel_values.to("cuda", dtype=net.dtype)
            assert tuple(x.shape) == (16, 3, 224, 224)
            vectors.append(net.encode_image(x).float())
        tokens = tok(
            queries, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to("cuda")
        text = net.encode_text(
            tokens.input_ids, attention_mask=tokens.attention_mask
        ).float()
        visual = torch.cat(vectors)
        assert tuple(visual.shape) == (192, 1280) and tuple(text.shape) == (
            len(queries),
            1280,
        )
        assert torch.all(visual.norm(dim=1) > 0) and torch.all(text.norm(dim=1) > 0)
        return (norm(text) @ norm(visual).T).cpu().numpy()


def work(d):
    assert ROOT == d / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(d)
    import torch
    from transformers import (
        AutoModel,
        AutoTokenizer,
        CLIPImageProcessor,
        CLIPModel,
        CLIPProcessor,
    )

    folder = d / "shards/s0"
    folder.mkdir(parents=True)
    cfg = read(d / "protocol.json")
    queries = read(d / "queries.json")
    done = 0
    for tag in ["eva", "clip"]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        path = cfg[tag]
        if tag == "eva":
            net = (
                AutoModel.from_pretrained(
                    path,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                )
                .eval()
                .to("cuda")
            )
            assert net.config.vision_config.image_size == 224
            proc = CLIPImageProcessor(
                size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224}
            )
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        else:
            net = (
                CLIPModel.from_pretrained(
                    path, local_files_only=True, torch_dtype=torch.float16
                )
                .eval()
                .to("cuda")
            )
            proc = CLIPProcessor.from_pretrained(
                path, local_files_only=True, use_fast=False
            )
        for k, qs in queries.items():
            _, times, images = load_small(d / "banks" / k)
            torch.cuda.synchronize()
            start = time.monotonic()
            args = images, list(qs.values()), net, proc
            scores = (
                encode(*args, tok, torch) if tag == "eva" else features(*args, torch)
            )
            seconds = time.monotonic() - start
            assert (
                scores.shape == (len(qs), 192)
                and np.isfinite(scores).all()
                and np.all(scores.std(1) > 0)
            )
            peak = torch.cuda.max_memory_allocated() // 2**20
            assert peak < LEASE
            if k == next(iter(queries)):
                second = (
                    encode(*args, tok, torch)
                    if tag == "eva"
                    else features(*args, torch)
                )
                delta = float(np.max(np.abs(scores - second)))
                assert delta <= 1e-5 and np.array_equal(
                    np.argsort(-scores, kind="stable")[:, :16],
                    np.argsort(-second, kind="stable")[:, :16],
                )
                write(folder / (tag + ".gate.json"), {"delta": delta, "key": k})
            write(
                folder / (k + "." + tag + ".json"),
                {
                    "uids": list(qs),
                    "times": times,
                    "scores": scores.tolist(),
                    "seconds": seconds,
                    "peak_mib": peak,
                },
            )
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": len(queries) * 2,
                    "completed": done,
                    "tag": tag,
                    "peak_mib": peak,
                },
            )
            del args
        del net, proc


def dispatch(entry, prepare_fn, work_fn, lease):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare_fn(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = entry
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = lease
        reader.supervise(d, list(a.gpu))
    else:
        work_fn(d)


if __name__ == "__main__":
    dispatch(ENTRY, prepare, work, LEASE)
