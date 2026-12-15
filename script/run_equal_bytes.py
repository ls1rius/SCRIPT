"""Replay candidate count versus image fidelity at about one MiB."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_long_reader as base
from script.run_capacity_curve import read, reader, write
from script_core.capacity_curve import top16
from script_core.equal_bytes import load_small, transcode
from script_core.long_memory import load

ENTRY = "script/run_equal_bytes.py"
DESIGN = "63a43e28d0b0ab354de838ab3c6623596865582bc41cf0ae4719559b28823ec2"


def prepare(curve, root):
    assert reader.sha(root / "design.json") == DESIGN
    videos = {}
    for i in range(5, 18):
        src = curve / "test" / f"batch-{i:03}"
        reader.clean.verify(src)
        p = read(src / "protocol.json")
        assert p["model"] == str(reader.MODEL_7B)
        for key, qs in read(src / "cases.json").items():
            assert key not in videos
            videos[key] = (len(qs), src)
    assert len(videos) == 83 and sum(x[0] for x in videos.values()) == 1274
    parts = [[] for _ in range(3)]
    for key in sorted(videos, key=lambda k: (-videos[k][0], k)):
        min(parts, key=lambda v: sum(videos[k][0] for k in v)).append(key)
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        out.mkdir()
        (out / "data").mkdir()
        queries = {}
        archived = {}
        labels = {}
        lengths = {}
        sources = {}
        for key in keys:
            src = videos[key][1]
            f = src / "states" / key / "compressed.bin"
            (out / "data" / (key + ".original")).symlink_to(f)
            lengths[key] = transcode(f, out / "data" / (key + ".small"))
            queries[key] = {}
            sources[key] = str(src)
            gold = read(src / "evaluation.json")
            for uid, q in read(src / "cases.json")[key].items():
                assert uid not in labels and gold[uid]["video"] == key
                labels[uid] = gold[uid]
                queries[key][uid] = {
                    "prompt": q["prompt"],
                    "query": q["prompt"].split("(A)")[0].strip(),
                }
                r = read(src / "shards/s0" / f"{uid}.json")
                archived[uid] = {k: r[k] for k in ("k64", "k192")}
                for arm, record in archived[uid].items():
                    assert (
                        record["times"] == q["selections"][arm]
                        and record["image_tokens"] == 1344
                    )
        plan = {
            "at": reader.now(),
            "questions": len(labels),
            "model": str(reader.MODEL_7B),
            "clip": str(base.CLIP),
            "design_sha": DESIGN,
        }
        for name, x in [
            ("protocol", plan),
            ("queries", queries),
            ("archived", archived),
            ("sources", sources),
            ("evaluation", labels),
            ("lengths", lengths),
        ]:
            write(out / (name + ".json"), x)
        shutil.copyfile(root / "design.json", out / "design.json")
        for d in ["script", "script_core"]:
            for file in (ROOT / d).rglob("*.py"):
                dest = out / "runtime" / file.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
        files = (
            list(out.glob("*.json"))
            + list((out / "runtime").rglob("*.py"))
            + list((out / "data").glob("*"))
        )
        write(
            out / "frozen_hashes.json",
            {str(f.relative_to(out)): reader.sha(f) for f in files},
        )
        print(j, len(labels), flush=True)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    import torch
    from transformers import CLIPModel, CLIPProcessor

    plan = read(out / "protocol.json")
    folder = out / "shards/s0"
    folder.mkdir(parents=True, exist_ok=False)
    reader.MODEL = Path(plan["model"])
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == 4
    model.letters = [t[0] for t in tokens]
    model.prefix = []
    net = (
        CLIPModel.from_pretrained(
            plan["clip"], local_files_only=True, torch_dtype=torch.float16
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        plan["clip"], local_files_only=True, use_fast=False
    )
    done = 0
    for key, qs in read(out / "queries.json").items():
        n, times, low = load_small(out / "data" / (key + ".small"))
        m, stamps, high = load(out / "data" / (key + ".original"), True)
        assert n == m and times == stamps
        scores = base.features(low, [q["query"] for q in qs.values()], net, proc, torch)
        write(
            folder / f"{key}.retrieval.json",
            {"uids": list(qs), "times": times, "scores": scores.tolist()},
        )
        for i, (uid, q) in enumerate(qs.items()):
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            chosen = top16(times, scores[i], range(192))
            result = {}
            modes = [("compact", chosen, low), ("original_pixels", chosen, high)]
            if not done:
                ref = read(out / "archived.json")[uid]["k192"]
                modes.insert(0, ("gate", ref["times"], high))
            for name, selected, images in modes:
                frames = [{"time": f"{t:.3f}"} for t in selected]
                rgb = [images[times.index(t)] for t in selected]
                start = time.monotonic()
                r = model.letters_of(final, frames, rgb)
                r.update(times=selected, seconds=time.monotonic() - start)
                assert (
                    r["image_tokens"] == 1344
                    and len(r["raw"]) == 4
                    and np.isfinite(r["raw"]).all()
                )
                if name == "gate":
                    delta = float(np.max(abs(np.subtract(r["raw"], ref["raw"]))))
                    assert delta <= 0.05 and np.argmax(r["raw"]) == np.argmax(
                        ref["raw"]
                    )
                    write(
                        folder / "gate.json",
                        {"uid": uid, "delta": delta, "tokens": tokens},
                    )
                else:
                    result[name] = r
            write(folder / f"{uid}.json", result)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": plan["questions"],
                    "completed": done,
                    "key": key,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert done == plan["questions"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--curve", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.curve.resolve(), root)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = base.LEASE
        reader.supervise(root, list(a.gpu))
    else:
        reader.clean.verify(root)
        work(root)
