"""Write query-blind TwinPast states from independent pre-query streams."""

import argparse, sys, os, json, hashlib
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_rgb import jobs, frames
from script.cache_merge_inputs import CLIP, freeze, reader, read, write, quantize
from script_core.twin_ledger import Ledger, SIZE
from script_core.online_retention import spread

ENTRY = "script/run_twin_ledger.py"
DESIGN = "bdee88f16759344800d7b83ca08701d60fbb819539a00e02880e1955d79fbfdb"


def metadata(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    f = ROOT / cfg["meta"]
    assert reader.sha(f) == cfg["meta_sha"]
    return {
        v["pair_id"]: v
        for v in map(json.loads, f.read_text().splitlines())
        if v["task"] in ["EOR", "HSR"]
    }


def prepare(root):
    meta = metadata(root)
    cfg = read(root / "design.json")
    d = root / "gpu"
    (d / "videos").mkdir(parents=True)
    src = ROOT / cfg["source"]
    tasks, _ = jobs(src)
    checks = {}
    for u, p, digest, end, case, cache, group in tasks:
        if u[:-2] not in meta:
            continue
        assert end == meta[u[:-2]]["t_query"] and reader.sha(p) == digest
        (d / "videos" / u).symlink_to(p.resolve())
        ref = np.load(cache, mmap_mode="r")
        checks[u] = dict(
            end=end,
            n=case["n"],
            rgb={
                str(i): [t, hashlib.sha256(x).hexdigest()]
                for i, t, x in zip(case["ordinals"], case["times"], ref, strict=True)
            },
        )
    a = ROOT / cfg["actions"]
    assert reader.sha(a) == cfg["action_sha"]
    (d / "actions.npy").symlink_to(a.resolve())
    assert len(checks) == 284 and sum(c["n"] for c in checks.values()) == 62556
    write(d / "protocol.json", dict(checks=checks, lease=5120, model=str(CLIP)))
    freeze(d, design=DESIGN)


def work(d):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    cv2.setNumThreads(1)
    actions = np.load(d / "actions.npy")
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
    hashes = {}
    seen = 0
    with torch.inference_mode():
        for uid, c in read(d / "protocol.json")["checks"].items():
            state = Ledger()
            batch = []
            matched = 0

            def flush():
                if not batch:
                    return
                x = proc(
                    images=[img for t, img in batch], return_tensors="pt"
                ).pixel_values.to("cuda", dtype=model.dtype)
                keys = model.get_image_features(pixel_values=x).cpu().numpy()
                for (t, img), key in zip(batch, keys, strict=True):
                    state.push(t, img, quantize(key), actions)
                batch.clear()

            for i, (t, img) in enumerate(frames(d / "videos" / uid, c["end"])):
                if str(i) in c["rgb"]:
                    assert [t, hashlib.sha256(img).hexdigest()] == c["rgb"][str(i)]
                    matched += 1
                batch.append((t, img))
                if len(batch) == 32:
                    flush()
            flush()
            assert (
                matched == len(c["rgb"])
                and state.n == c["n"]
                and len(state.data) == SIZE
            )
            assert [x[0] for x in state.slots()] == spread(state.n, 8)
            f = out / (uid + ".bin")
            f.write_bytes(state.data)
            hashes[uid] = reader.sha(f)
            seen += state.n
            write(
                out / "progress.json",
                dict(
                    at=reader.now(),
                    completed=len(hashes),
                    planned=284,
                    arrivals=seen,
                    peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                ),
            )
    assert seen == 62556
    write(out / "hashes.json", hashes)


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
