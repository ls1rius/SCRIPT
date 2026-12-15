"""Matched four-second support. Direct letter readout of 16 frames from each 192-slot policy."""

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
from script.run_online_pilot import read, reader, write
from script_core.capacity_curve import top16
from script_core.long_memory import load
from script_core.transition_memory import MODES

ENTRY = "script/run_transition_reader.py"
DESIGN = "8d1b52ca80ae8fbdf250fd03bba6493e9e05f3c66af2e69fd9520bc956905ef1"
PAIRS = [("high", "phase"), ("high", "first"), ("low", "phase"), ("low", "first")]


def payload(out, key, arm):
    return (
        out / "states" / key / "compressed.bin"
        if arm == "first"
        else out / "transition" / key / (arm + ".bin")
    )


def prepare(series, study, keys, out):
    if reader.sha(study / "design.json") != DESIGN:
        raise ValueError("design mismatch")
    base.prepare(series, keys, out)
    (out / "transition").symlink_to(study / "states", target_is_directory=True)
    paths = read(out / "frozen_hashes.json")
    for key in keys:
        rel = f"transition/{key}/meta.json"
        meta = read(out / rel)
        parents = read(out / "states" / key / "metadata.json")
        assert meta["key"] == key and meta["archive"] == parents["archive"]
        assert not meta["short"] and meta["samples"] == parents["samples"] >= 769
        assert abs(meta["seconds"] - parents["seconds"]) < 1e-6
        paths[rel] = reader.sha(out / rel)
        for m in MODES:
            file = payload(out, key, m)
            digest = reader.sha(file)
            if digest != meta["hashes"][m]:
                raise ValueError((key, m, "unexpected payload hash"))
            paths[str(file.relative_to(out))] = digest
    protocol = read(out / "protocol.json")
    plan = {
        k: protocol[k]
        for k in ("keys", "questions", "model", "clip", "byte_limit", "read_images")
    }
    plan.update(
        arms=list(MODES), primary=PAIRS[:2], secondary=PAIRS[2:], design_sha=DESIGN
    )
    write(out / "protocol.json", plan)
    paths["protocol.json"] = reader.sha(out / "protocol.json")
    shutil.copyfile(study / "design.json", out / "design.json")
    paths["design.json"] = DESIGN
    write(out / "frozen_hashes.json", paths)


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
        pixels = {}
        banks = {}
        for m in MODES:
            _, times, images = load(payload(out, key, m), True)
            for t, im in zip(times, images):
                if t in pixels:
                    assert im.tobytes() == pixels[t].tobytes()
                else:
                    pixels[t] = im
            scores = base.features(
                images, [q["query"] for q in qs.values()], net, proc, torch
            )
            banks[m] = {"times": times, "scores": scores.tolist()}
        write(folder / f"{key}.retrieval.json", {"uids": list(qs), "banks": banks})
        for i, (uid, q) in enumerate(qs.items()):
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            result = {}
            cache = {}
            for m, bank in banks.items():
                chosen = top16(bank["times"], bank["scores"][i], range(192))
                if tuple(chosen) in cache:
                    result[m] = dict(
                        cache[tuple(chosen)], reuse="same_input", seconds=None
                    )
                    continue
                frames = [{"time": f"{t:.3f}"} for t in chosen]
                rgb = [pixels[t] for t in chosen]
                start = time.monotonic()
                r = model.letters_of(final, frames, rgb)
                r.update(times=chosen, seconds=time.monotonic() - start)
                if not done and m == "first":
                    repeat = model.letters_of(final, frames, rgb)
                    delta = float(np.max(abs(np.subtract(r["raw"], repeat["raw"]))))
                    assert delta <= 0.05
                    write(
                        folder / "gate.json",
                        {"uid": uid, "delta": delta, "tokens": tokens},
                    )
                assert (
                    r["image_tokens"] == 1344
                    and len(r["raw"]) == 4
                    and np.isfinite(r["raw"]).all()
                )
                result[m] = cache[tuple(chosen)] = r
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
    p.add_argument("cmd", choices=["supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    args = p.parse_args()
    root = args.out.resolve()
    if args.cmd == "supervise":
        if not args.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = base.LEASE
        reader.supervise(root, list(args.gpu))
    else:
        work(root)
