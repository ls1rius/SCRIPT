"""Use a pre-query compaction pass over the bounded state, then cold reopen."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_long_reader import CLIP, read, reader, write
from script_core.long_memory import CAPACITY, COUNT, SLOT, load
from script_core.sealed_index import BATCH, Index, layout, seal

ENTRY = "script/run_sealed_index.py"
DESIGN = "1e8283047a49fae814c223e565caf168b941c5bfd220570f08fc82e980a320ac"


def prepare(series, out):
    assert not out.exists() and reader.sha(out.parent / "design.json") == DESIGN
    out.mkdir()
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    cases = {}
    wanted = []
    for d in sorted((series / "states").iterdir()):
        if not (d / "metadata.json").is_file():
            continue
        m = read(d / "metadata.json")
        path = d / "compressed.bin"
        assert d.name == m["key"] and m["hashes"]["compressed.bin"] == reader.sha(path)
        with path.open("rb") as f:
            _, _, size = layout(f)
        cases[d.name] = {"expected": size, "samples": m["samples"]}
        wanted.append(out / "states" / d.name / "compressed.bin")
    # For evaluation only. Do not open the text file in the build loop.
    queries = {}
    for row in map(json.loads, (series / "lv.jsonl").read_text().splitlines()):
        queries[row["key"]] = {
            str(q["uid"]): q["question"].split("(A)")[0].strip() for q in row["qa"]
        }
    assert (
        set(cases) == set(queries)
        and len(cases) == 103
        and sum(map(len, queries.values())) == 1549
    )
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "series": str(series),
            "design_sha": DESIGN,
            "clip": str(CLIP),
            "capacity": CAPACITY,
            "videos": cases,
        },
    )
    write(out / "queries.json", queries)
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for d in ["script", "script_core"]:
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = list(out.glob("*.json")) + list((out / "runtime").rglob("*.py")) + wanted
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )
    print(len(cases), max(c["expected"] for c in cases.values()), CAPACITY)


def worker(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    plan = read(out / "protocol.json")
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    sealed = out / "index"
    sealed.mkdir()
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

    def encode(images):
        x = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=x).cpu().numpy()

    def sim(v, text):
        matrix = torch.from_numpy(v.copy()).to("cuda", dtype=torch.float32)
        return (text @ F.normalize(matrix).T).cpu().numpy()

    def now():
        torch.cuda.synchronize()
        return time.monotonic()

    def progress(phase, n):
        write(
            folder / "progress.json",
            {
                "at": reader.now(),
                "phase": phase,
                "completed": n,
                "planned": 2 * len(plan["videos"]),
                "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
            },
        )

    with torch.inference_mode():
        builds = {}
        for key, meta in plan["videos"].items():
            # Model scratch is discarded. Use the copied state only as a writable workspace.
            tmp = sealed / (key + ".part")
            shutil.copyfile(out / "states" / key / "compressed.bin", tmp)
            t = now()
            with tmp.open("r+b") as f:
                if not seal(f, encode):
                    raise ValueError(
                        "insufficient space for all keys, use original scan"
                    )
            builds[key] = {
                "seconds": now() - t,
                "bytes": tmp.stat().st_size,
                "sha": reader.sha(tmp),
            }
            assert tmp.stat().st_size == meta["expected"] <= CAPACITY
            tmp.rename(sealed / (key + ".idx"))
            write(folder / "builds.json", builds)
            progress("seal", len(builds))
        queries = read(out / "queries.json")
        for j, (key, meta) in enumerate(plan["videos"].items()):
            texts = queries[key]
            t = now()
            tok = proc(
                text=list(texts.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(net.get_text_features(**tok).float())
            text_s = now() - t
            path = sealed / (key + ".idx")
            with path.open("rb") as f:
                t = now()
                index = Index(f)
                keys = index.keys()
                matrix = sim(keys, text)
                search_s = now() - t
                assert index.decodes == 0
                selected = []
                t = now()
                for values in matrix:
                    selected.append([s for s, _ in index.get(values)])
                decode_s = now() - t
                assert index.decodes == 16 * len(texts)
                # Independent full scan after indexed retrieval. No index-derived pixels.
                t = now()
                original = out / "states" / key / "compressed.bin"
                n, times, imgs = load(original, True)
                assert n == index.arrivals == meta["samples"]
                ref = np.concatenate(
                    [encode(imgs[i : i + BATCH]) for i in range(0, COUNT, BATCH)]
                )
                expected = sim(ref, text)
                scan_s = now() - t
                raw = original.read_bytes()
                for i, s in enumerate(times):
                    stamp, payload = index.record(i)
                    start = 4 + i * SLOT
                    assert (
                        stamp / 1000 == s
                        and raw[start + 8 : start + 8 + len(payload)] == payload
                    )
                    assert len(payload) == int.from_bytes(
                        raw[start + 4 : start + 8], "little"
                    )
                baseline = [
                    [times[k] for k in sorted(np.argsort(-x, kind="stable")[:16])]
                    for x in expected
                ]
                info = {
                    "uid": list(texts),
                    "scores": matrix.tolist(),
                    "selected": selected,
                    "changed": sum(x != y for x, y in zip(selected, baseline)),
                    "key_mismatches": int(np.count_nonzero(keys != ref)),
                    "max_key_delta": float(np.max(abs(keys.astype(float) - ref))),
                    "max_score_delta": float(np.max(abs(matrix - expected))),
                    "text_s": text_s,
                    "search_s": search_s,
                    "decode_s": decode_s,
                    "scan_s": scan_s,
                    "decodes": index.decodes,
                }
                write(folder / (key + ".json"), info)
            progress("reopen", len(builds) + j + 1)


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    folder = out / "shards/s0"
    builds = read(folder / "builds.json")
    assert set(builds) == set(read(out / "protocol.json")["videos"])
    qs = read(out / "queries.json")
    rows = []
    for key, b in builds.items():
        path = out / "index" / (key + ".idx")
        assert (
            reader.sha(path) == b["sha"]
            and path.stat().st_size == b["bytes"] <= CAPACITY
        )
        x = read(folder / (key + ".json"))
        assert x["uid"] == list(qs[key]) and x["decodes"] == 16 * len(qs[key])
        rows.append(x)
    info = {
        k: sum(r[k] for r in rows)
        for k in [
            "text_s",
            "search_s",
            "decode_s",
            "scan_s",
            "key_mismatches",
            "decodes",
            "changed",
        ]
    }
    for k in ["max_key_delta", "max_score_delta"]:
        info[k] = max(r[k] for r in rows)
    info.update(
        videos=len(rows),
        questions=sum(len(x["uid"]) for x in rows),
        packets=len(rows) * COUNT,
        at=reader.now(),
        build_s=sum(b["seconds"] for b in builds.values()),
        bytes=np.percentile(
            [b["bytes"] for b in builds.values()], [0, 50, 100]
        ).tolist(),
    )
    assert info["questions"] == 1549
    write(out / "reopen.json", info)
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--series", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.series.resolve(), root)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        worker(root)
    else:
        report(root)
