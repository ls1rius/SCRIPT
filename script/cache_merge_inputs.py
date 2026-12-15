"""Offline independent feature cache for causal retention experiments."""

import argparse, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import CLIP, freeze, read, reader, tape, write
from script_core.packet_key8 import quantize
from script_core.sealed_index import HEADER, decode
from script_core.nested_memory import rank

ENTRY = "script/cache_merge_inputs.py"
DESIGN = "21e1955e1862060ee9c5868b859db242cd82c785d0eb671ba51474d2b0785a1a"


def prepare(root):
    src = ROOT / "workdirs/online-key8-full-20261213-r1/gpu"
    d = root / "gpu"
    (d / "tapes").mkdir(parents=True)
    (d / "protocol.json").symlink_to((src / "protocol.json").resolve())
    for k, v in read(src / "protocol.json")["streams"].items():
        p = src / "tapes" / k
        assert reader.sha(p) == v["sha"]
        (d / "tapes" / k).symlink_to(p.resolve())
    (d / "queries.json").symlink_to(
        (ROOT / "workdirs/online-key8-20261213-r1/gpu/queries.json").resolve(
            strict=True
        )
    )
    freeze(d, design=DESIGN)


def admissions(stream):
    import heapq

    heap = []
    for i, p in enumerate(tape(stream)):
        r = -rank(i)
        if len(heap) < 192:
            heapq.heappush(heap, r)
        elif r > heap[0]:
            heapq.heapreplace(heap, r)
        else:
            continue
        yield i, p


def work(d, *, planned=83, expected=63242):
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
    calls = 0
    with torch.inference_mode():
        for j, (k, qs) in enumerate(read(d / "queries.json").items(), 1):
            idx, ts, keys, images = [], [], [], []

            def flush():
                if images:
                    x = proc(images=images, return_tensors="pt").pixel_values.to(
                        "cuda", dtype=model.dtype
                    )
                    keys.extend(
                        map(
                            quantize,
                            model.get_image_features(pixel_values=x).cpu().numpy(),
                        )
                    )
                    images.clear()

            with (d / "tapes" / k).open("rb") as f:
                for i, p in admissions(f):
                    idx.append(i)
                    ts.append(HEADER.unpack_from(p)[0])
                    images.append(decode(p[8:]))
                    if len(images) == 32:
                        flush()
                flush()
            calls += len(idx)
            t = proc(
                text=list(qs.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = (
                torch.nn.functional.normalize(model.get_text_features(**t).float())
                .cpu()
                .numpy()
            )
            np.savez(
                out / (k + ".npz"), idx=idx, ts=ts, keys=keys, text=text, uids=list(qs)
            )
            write(
                out / "progress.json",
                dict(at=reader.now(), completed=j, planned=planned, calls=calls),
            )
    assert calls == expected and j == planned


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
