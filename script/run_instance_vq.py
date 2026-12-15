"""Write VQ prefixes before encoding the separate query exemplars."""

import argparse, sys, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.prepare_instance_vq import collect, read, write, reader, DESIGN
from script.run_key8 import CLIP, freeze
from script_core.instance_bank import InstanceBank, views, SIZE

ENTRY = "script/run_instance_vq.py"


def prepare(root):
    rows = collect(root)
    assert rows == read(root / "cases.json")
    d = root / "gpu"
    captures = read(root / "capture.json")
    plans = {}
    titles = {}
    for name in ("frames", "exemplars"):
        (d / name).mkdir(parents=True)
    for k, m in captures.items():
        if m["n"]:
            p = root / "frames" / (k + ".npy")
            assert reader.sha(p) == m["sha"]
            (d / "frames" / p.name).symlink_to(p.resolve())
            plans[k] = sorted({v["n"] for v in rows.values() if v["clip"] == k})
            assert plans[k][-1] == m["n"]
        for uid, z in m["crops"].items():
            p = root / "exemplars" / (uid + ".npy")
            assert reader.sha(p) == z["sha"] and rows[uid]["crop_clip"] == k
            (d / "exemplars" / p.name).symlink_to(p.resolve())
            titles[uid] = "a photo of a " + rows[uid]["title"]
    assert len(plans) == 89 and titles.keys() == rows.keys()
    write(d / "protocol.json", dict(plans=plans, lease=5120, model=str(CLIP)))
    write(d / "titles.json", titles)
    freeze(d, design=DESIGN)


def work(d):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    import torch
    from transformers import CLIPModel, CLIPProcessor
    from PIL import Image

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

    def features(seq):
        x = proc(
            images=[Image.fromarray(a) for a in seq], return_tensors="pt"
        ).pixel_values.to("cuda", dtype=model.dtype)
        return model.get_image_features(pixel_values=x).float().cpu().numpy()

    seen = 0
    hashes = {}

    def log(j, phase):
        write(
            out / "progress.json",
            dict(
                at=reader.now(),
                completed=j,
                planned=89,
                phase=phase,
                frames=seen,
                snapshots=len(hashes),
                peak_mib=torch.cuda.max_memory_allocated() // 2**20,
            ),
        )

    with torch.inference_mode():
        for j, (k, prefixes) in enumerate(
            read(d / "protocol.json")["plans"].items(), 1
        ):
            memory = InstanceBank()
            stream = np.load(d / "frames" / (k + ".npy"), mmap_mode="r")
            for n in prefixes:
                while memory.n < n:
                    begin = memory.n
                    images = stream[begin : min(n, begin + 6)]
                    batch = features([a for rgb in images for a in views(rgb)]).reshape(
                        len(images), 5, 768
                    )
                    for rgb, x in zip(images, batch, strict=True):
                        memory.push(memory.n * 1000, rgb, x)
                        seen += 1
                assert len(memory.data) == SIZE
                p = out / (k + "_" + str(n) + ".bin")
                p.write_bytes(memory.data)
                hashes[p.name] = reader.sha(p)
                memory = InstanceBank(p.read_bytes())
            log(j, "write")
        assert seen == 8911
        write(out / "states.json", hashes)
        log(j, "query")
        titles = read(d / "titles.json")
        ids = sorted(titles)
        crops = []
        text = []
        for pos in range(0, len(ids), 12):
            names = ids[pos : pos + 12]
            batch = [
                img for u in names for img in np.load(d / "exemplars" / (u + ".npy"))
            ]
            crops.extend(features(batch).reshape(len(names), 2, 768))
            tokens = proc(
                text=[titles[u] for u in names],
                return_tensors="pt",
                padding=True,
                max_length=77,
                truncation=True,
            ).to("cuda")
            text.extend(model.get_text_features(**tokens).float().cpu().numpy())
        np.savez(out / "queries.npz", ids=ids, crops=crops, text=text)
        log(j, "done")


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
