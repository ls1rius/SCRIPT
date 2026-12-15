"""Factorial endpoint comparison of CLIP batch shape and key codec."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_pack6_shift import (
    Key8,
    PackedStream,
    freeze,
    load,
    pack,
    read,
    reader,
    top16,
    unpack,
    write,
)
from script_core.packet_key8 import quantize

ENTRY = "script/run_key_factor.py"
DESIGN = "2346640ad146bd1de300d7503f491c524f5827ac1c89534c431f69357af1a4c5"
ARMS = ["i1", "i4", "m1", "m4"]


def prepare(out, src):
    base = src / "gpu"
    reader.clean.verify(base)
    assert read(src / "report.json")["complete"] and read(base / "report.json")["exact"]
    p = read(base / "protocol.json")
    q = read(base / "queries.json")
    out.mkdir()
    (out / "data").mkdir()
    for k in q:
        for suffix in (".key8", ".original"):
            (out / "data" / (k + suffix)).symlink_to(base / "data" / (k + suffix))
        dest = base / "shards/s0" / (k + ".packed")
        assert reader.sha(dest) == read(base / "shards/s0" / (k + ".json"))["sha"]
        (out / "data" / dest.name).symlink_to(dest)
    write(out / "queries.json", q)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "key8": p["source"],
            "clip": p["clip"],
        },
    )
    freeze(out, design=DESIGN)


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
    path = read(out / "protocol.json")["clip"]
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    with torch.inference_mode():
        for pos, (k, qs) in enumerate(read(out / "queries.json").items(), 1):
            data = out / "data"
            old = Key8.restore((data / (k + ".key8")).read_bytes())
            ref = PackedStream.restore((data / (k + ".packed")).read_bytes())
            n, times, images = load(data / (k + ".original"), True)
            assert n == old.n == ref.n and times == old.times()
            matrices = {}
            checks = {}
            for size in (1, 4):
                parts = []
                for i in range(0, len(images), size):
                    px = proc(
                        images=images[i : i + size], return_tensors="pt"
                    ).pixel_values.to("cuda", dtype=net.dtype)
                    parts.append(net.get_image_features(pixel_values=px).cpu().numpy())
                x = np.concatenate(parts)
                ix = np.stack([quantize(z) for z in x])
                mx = pack(x, 6, "mix")
                if size == 1:
                    checks["i1"] = int((ix != old.matrix()).any(axis=1).sum())
                else:
                    checks["m4"] = int((mx != ref.codes()).any(axis=1).sum())
                matrices["i" + str(size)] = ix
                matrices["m" + str(size)] = unpack(mx, 6, "mix")
            q = proc(
                text=list(qs.values()),
                return_tensors="pt",
                truncation=True,
                max_length=77,
                padding=True,
            ).to("cuda")
            text = F.normalize(net.get_text_features(**q).float())
            choices = {}
            for a in ARMS:
                vec = F.normalize(
                    torch.from_numpy(matrices[a]).to("cuda", dtype=torch.float32)
                )
                scores = (text @ vec.T).cpu().numpy()
                assert np.isfinite(scores).all()
                choices[a] = [top16(times, s, range(192)) for s in scores]
            write(
                folder / (k + ".json"),
                {"uids": list(qs), "choices": choices, "code_mismatch": checks},
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": 83,
                    "completed": pos,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    p = read(out / "protocol.json")
    src = Path(p["source"]) / "gpu"
    old = Path(p["key8"])
    q8 = {
        u: q["selections"]["key8"]
        for d in sorted(old.glob("part-*"))
        for qs in read(d / "queries.json").values()
        for u, q in qs.items()
    }
    changes = {a: 0 for a in ("i1", "m4")}
    codes = changes.copy()
    hits = {}
    for k, qs in read(out / "queries.json").items():
        item = read(out / "shards/s0" / (k + ".json"))
        mixed = read(src / "shards/s0" / (k + ".json"))
        assert list(qs) == item["uids"] == mixed["uids"]
        for a in codes:
            codes[a] += item["code_mismatch"][a]
        for i, u in enumerate(qs):
            s = {k: v[i] for k, v in item["choices"].items()}
            assert all(t == sorted(set(t)) and len(t) == 16 for t in s.values())
            changes["m4"] += s["m4"] != mixed["choices"]["A"][i]
            changes["i1"] += s["i1"] != q8[u]
            for j, a in enumerate(ARMS):
                for b in ARMS[j + 1 :]:
                    hits.setdefault(a + "_" + b, []).append(len(set(s[a]) & set(s[b])))
    assert all(len(v) == 1274 for v in hits.values())
    pairs = {
        k: {"shared": float(np.mean(v)), "changed": len(v) - v.count(16)}
        for k, v in hits.items()
    }
    exact = not any(codes.values()) and not any(changes.values())
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "exact": exact,
            "changed_codes": codes,
            "changed_lists": changes,
            "pairs": pairs,
        },
    )
    print(exact, codes, changes, pairs)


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
