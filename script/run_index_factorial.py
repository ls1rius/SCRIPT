"""Separate text batching, matrix geometry and archived visual index at retrieval."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.long_memory import load
from script_core.sealed_index import Index

DESIGN = "ae6ffc0708f0713bc54fc2de123a14fbff47e2591c676c678e07a4304c615746"
ENTRY = "script/run_index_factorial.py"


def prepare(out, src):
    assert reader.sha(out.parent / "design.json") == DESIGN and not out.exists()
    reader.clean.verify(src)
    earlier = Path(read(src / "protocol.json")["source"])
    reader.clean.verify(earlier)
    assert read(src / "report.json")["scores"]["changed"] == 28
    out.mkdir()
    for name, path in [
        ("states", earlier / "states"),
        ("index", src / "index"),
        ("batch", src / "previous"),
        ("single", src / "shards/s0"),
    ]:
        (out / name).symlink_to(path, target_is_directory=True)
    shutil.copyfile(src / "queries.json", out / "queries.json")
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "clip": read(src / "protocol.json")["clip"],
            "design": DESIGN,
        },
    )
    files = []
    for k in read(out / "queries.json"):
        files.extend(
            [
                out / "states" / k / "compressed.bin",
                out / "index" / (k + ".idx"),
                out / "batch" / (k + ".json"),
                out / "single" / (k + ".json"),
            ]
        )
    for d in ["script", "script_core"]:
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files += list(out.glob("*.json")) + list((out / "runtime").rglob("*.py"))
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def effect(x, y):
    assert x.shape == y.shape and np.isfinite(x - y).all()
    a, b = [
        np.sort(np.argsort(-z, axis=1, kind="stable")[:, :16], axis=1) for z in [x, y]
    ]
    ordered = np.sort(x, axis=1)
    gaps = ordered[:, -16] - ordered[:, -17]
    delta = abs(x - y).max(axis=1)
    changed = (a != b).any(axis=1)
    assert not (changed & (gaps > 2 * delta + 1e-8)).any()
    return {
        "changed": int(changed.sum()),
        "max_delta": float(delta.max()),
        "safe": int((gaps > 2 * delta).sum()),
        "changed_scores": int((x != y).sum()),
    }


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    spec = read(out / "protocol.json")
    model = (
        CLIPModel.from_pretrained(
            spec["clip"], local_files_only=True, torch_dtype=torch.float16
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        spec["clip"], local_files_only=True, use_fast=False
    )

    def multiply(text, visual, one):
        if one:
            x = torch.cat([text[i : i + 1] @ visual.T for i in range(len(text))])
        else:
            x = text @ visual.T
        return x.cpu().numpy().astype(float)

    with torch.inference_mode():
        for j, (key, queries) in enumerate(read(out / "queries.json").items()):
            a = read(out / "batch" / (key + ".json"))
            b = read(out / "single" / (key + ".json"))
            assert a["uid"] == list(queries) == list(b)
            single = torch.tensor(
                [v["vector"] for v in b.values()], dtype=torch.float32, device="cuda"
            )
            tok = proc(
                text=list(queries.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            full = F.normalize(model.get_text_features(**tok).float())
            with (out / "index" / (key + ".idx")).open("rb") as f:
                index = Index(f)
                keys = F.normalize(
                    torch.from_numpy(index.keys().copy()).to(
                        "cuda", dtype=torch.float32
                    )
                )
            _, _, images = load(out / "states" / key / "compressed.bin", True)
            parts = []
            for i in range(0, 192, 16):
                pixels = proc(
                    images=images[i : i + 16], return_tensors="pt"
                ).pixel_values.to("cuda", dtype=model.dtype)
                parts.append(model.get_image_features(pixel_values=pixels).float())
            reencoded = F.normalize(torch.cat(parts))
            bm, br, sm, sr = [
                multiply(z, keys, row) for z in [full, single] for row in [False, True]
            ]
            scan = multiply(single, reencoded, True)
            comparisons = {
                name: effect(x, y)
                for name, x, y in [
                    ("batch_replay", np.array(a["scores"]), bm),
                    ("single_replay", np.array([v["scores"] for v in b.values()]), sr),
                    ("index_vs_scan", sr, scan),
                    ("batch_product", bm, br),
                    ("single_product", sm, sr),
                    ("text_at_matrix", bm, sm),
                    ("text_at_row", br, sr),
                    ("joint", bm, sr),
                ]
            }
            write(
                folder / (key + ".json"),
                {
                    "n": len(queries),
                    "effects": comparisons,
                    "max_text_diff": float(torch.max(torch.abs(full - single))),
                    "max_key_diff": float(torch.max(torch.abs(keys - reencoded))),
                },
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": j + 1,
                    "planned": 103,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


def report(out):
    reader.clean.verify(out)
    rows = [read(out / "shards/s0" / (k + ".json")) for k in read(out / "queries.json")]
    assert len(rows) == 103 and sum(x["n"] for x in rows) == 1549
    results = {
        name: {
            k: (max if k == "max_delta" else sum)(r["effects"][name][k] for r in rows)
            for k in vals
        }
        for name, vals in rows[0]["effects"].items()
    }
    value = {
        "at": reader.now(),
        "effects": results,
        **{k: max(r[k] for r in rows) for k in ["max_text_diff", "max_key_diff"]},
    }
    write(out / "report.json", value)
    print(value)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        report(root)
