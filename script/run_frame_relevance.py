"""Score a question with one stored picture per independent VLM sequence."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_index_route import LEASE, archive, freeze, read, reader, write
from script_core.clock_query import target

DESIGN = "9c8414d2b34b2c02ca7ac2f82e611baa230a60895d98a9aea76f9de33ccce620"
ENTRY = "script/run_frame_relevance.py"
BATCH = 16


def prompt(stem):
    if target(stem) is not None or not stem.strip() or "<|" in stem:
        raise ValueError("expected a question without clock or template markers")
    return [
        {
            "role": "system",
            "content": "You judge whether a video frame contains useful visual evidence for a question.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": f"Question: {stem}\nDoes this frame show evidence that would help answer this question? Reply with Yes or No.",
                },
            ],
        },
    ]


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    parent = ROOT / cfg["source"]
    assert reader.sha(parent / "design.json") == cfg["design"]
    d = parent / "7b"
    assert reader.sha(d / "frozen_hashes.json") == cfg["frozen"]
    reader.clean.verify(d)
    spec = read(parent / "design.json")
    base = ROOT / spec["index"] / "gpu"
    assert reader.sha(base / "shards/s0/builds.json") == spec["index_sha"]
    builds = read(base / "shards/s0/builds.json")
    stems = read(base / "queries.json")
    jobs = {}
    paths = {}
    for u, z in read(d / "routes.json").items():
        if z["clock"]:
            continue
        k = z["key"]
        if k not in jobs:
            path = (d / "banks" / ("index_N_" + k)).resolve(strict=True)
            assert reader.sha(path) == builds[k]["sha"]
            paths[k] = path
            jobs[k] = {}
        stem = stems[k][u]
        assert stem == z["prompt"].split("(A)")[0].strip()
        prompt(stem)
        jobs[k][u] = stem
    assert len(jobs) == 82 and sum(map(len, jobs.values())) == 1096
    return jobs, paths


def prepare(root):
    jobs, paths = sources(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, path in paths.items():
        (d / "banks" / ("index_" + k)).symlink_to(path)
        assert len(archive(d / "banks" / ("index_" + k))[2]) == 192
    write(d / "queries.json", jobs)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "questions": 1096,
            "batch": BATCH,
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("prepared", len(jobs), flush=True)


def work(d):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    dest = d / "shards/s0"
    dest.mkdir(parents=True)
    reader.MODEL = reader.MODEL_7B
    reader.PER_GPU = "18GiB"
    reader.GPU_COUNT = 1
    assert read(d / "protocol.json")["model"] == str(reader.MODEL)
    r = reader.Reader32()
    torch = r.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = r.processor.tokenizer
    yn = [tok.encode(w, add_special_tokens=False) for w in ("Yes", "No")]
    assert all(len(z) == 1 for z in yn) and yn[0] != yn[1]
    letters = [z[0] for z in yn]

    def batch(ids, px, grid):
        b = len(grid)
        x = ids.expand(b, -1).contiguous()
        out = r.model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            pixel_values=px,
            image_grid_thw=grid,
            logits_to_keep=1,
            use_cache=False,
        )
        z = out.logits[:, -1, letters].float()
        assert z.shape == (b, 2)
        return z

    count = 0
    reuse = None
    if (d / "resume.json").exists():
        from script.resume_memory import Prefix

        reuse = Prefix(d)
    start = time.perf_counter()
    with torch.inference_mode():
        for key, qs in read(d / "queries.json").items():
            _, times, images = archive(d / "banks" / ("index_" + key))
            # Processor output reused as transient scratch within this video only.
            # No model hidden state or cross-question information is shared.
            data = r.processor.image_processor(images=images, return_tensors="pt")
            grids = data.image_grid_thw
            px = data.pixel_values
            assert (
                grids.shape == (192, 3)
                and torch.all(grids == grids[:1])
                and int(grids[0].prod()) == 336
                and px.shape[0] == 192 * 336
            )
            for u, stem in qs.items():
                if reuse and reuse.restore(u):
                    count += 1
                    continue
                wall = time.perf_counter()
                message = r.processor.apply_chat_template(
                    prompt(stem), tokenize=False, add_generation_prompt=True
                )
                single = r.processor(
                    text=[message], images=images[:1], return_tensors="pt"
                )
                assert torch.equal(single.pixel_values, px[:336])
                ids = single.input_ids.to("cuda")
                assert (ids == r.pad).sum().item() == 84 and ids.size(1) < 512
                scores = []
                for i in range(0, 192, BATCH):
                    grid = grids[i : i + BATCH].to("cuda")
                    block = px[i * 336 : (i + BATCH) * 336].to(
                        "cuda", dtype=r.model.dtype
                    )
                    z = batch(ids, block, grid)
                    if count == 0 and i == 0:
                        flipped = block.view(BATCH, 336, -1).flip(0).reshape_as(block)
                        reverse = batch(ids, flipped, grid).flip(0)
                        again = batch(ids, block, grid)
                        assert (
                            torch.equal(z, again)
                            and torch.equal(z, reverse)
                            and z.diff(dim=1).unique().numel() > 1
                        )
                        write(
                            dest / "gate.json",
                            {
                                "uid": u,
                                "repeat": True,
                                "reverse_batch": True,
                                "tokens": letters,
                                "image_tokens": 84,
                                "spread": int(z.diff(dim=1).unique().numel()),
                            },
                        )
                    scores.append(z)
                logits = torch.cat(scores).cpu().numpy()
                assert logits.shape == (192, 2) and np.isfinite(logits).all()
                write(
                    dest / (u + ".json"),
                    {
                        "key": key,
                        "times": times,
                        "logits": logits.tolist(),
                        "tokens": ids.size(1),
                        "seconds": time.perf_counter() - wall,
                    },
                )
                count += 1
                write(
                    dest / "progress.json",
                    {
                        "at": reader.now(),
                        "planned": 1096,
                        "completed": count,
                        "images": count * 192,
                        "seconds": time.perf_counter()
                        - start
                        + (reuse.prior_seconds if reuse else 0),
                        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                    },
                )
            del data, grids, px, images
    assert count == 1096


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        work(d)
