"""Standalone visual retrieval benchmark with balanced order across four rounds."""

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_k64_recheck import unpack
from script.run_long_reader import CLIP, read, reader, write
from script_core.capacity_curve import top16
from script_core.equal_bytes import load_small
from script_core.packet_key8 import Key8

DESIGN = "7cf86f2a2a221bf53969ee4f5263a03253cd567c35a138fc3fa6283270eec074"
ENTRY = "script/run_key8_latency.py"
ARMS = ("key8", "rescan4693", "scan5461", "k64")


def digest(tag):
    return hashlib.sha256(("1213/" + tag).encode()).digest()


def prepare(out, src, small):
    assert reader.sha(out.parent / "design.json") == DESIGN
    reader.clean.verify(src)
    reader.clean.verify(small)
    assert (
        read(src / "report.json")["complete"]
        and read(small / "report.json")["changed_lists"] == 0
    )
    orig = Path(read(src / "protocol.json")["source"])
    cases = {}
    out.mkdir()
    (out / "data").mkdir()
    builds = read(src / "shards/s0/builds.json")
    for part in sorted(orig.glob("part-*")):
        reader.clean.verify(part)
        for key, qs in read(part / "queries.json").items():
            uid = min(qs, key=lambda u: digest(key + "/" + u))
            info = read(src / "shards/s0" / (key + ".json"))
            j = info["uids"].index(uid)
            target = {k: top16(info["times"], info[k][j], range(192)) for k in ARMS[:2]}
            target["k64"] = read(part / "archived.json")[uid]["k64"]["times"]
            target["scan5461"] = read(part / "shards/s0" / (uid + ".json"))["compact"][
                "times"
            ]
            bank = src / "shards/s0" / (key + ".key8")
            assert reader.sha(bank) == builds[key]["sha"]
            for label, f in [
                ("key8", bank),
                ("k64", small / "packets" / key),
                ("scan5461", part / "data" / (key + ".small")),
            ]:
                (out / "data" / (key + "." + label)).symlink_to(f)
            cases[key] = {"uid": uid, "stem": qs[uid]["query"], "expected": target}
    assert len(cases) == 83
    write(out / "cases.json", cases)
    write(
        out / "protocol.json",
        {"at": reader.now(), "clip": str(CLIP), "questions": 83, "rounds": 4},
    )
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for d in ("script", "script_core"):
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = [p for p in out.rglob("*") if p.is_file()]
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise RuntimeError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    path = read(out / "protocol.json")["clip"]
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    cases = read(out / "cases.json")

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def measure(k, arm):
        start = clock()
        t = proc(
            text=[cases[k]["stem"]],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=77,
        ).to("cuda")
        text = F.normalize(net.get_text_features(**t).float())
        t1 = clock()
        file = out / "data" / (k + "." + ("key8" if arm == "rescan4693" else arm))
        if arm == "k64":
            times, images = unpack(file)
        elif arm == "scan5461":
            _, times, images = load_small(file)
        else:
            bank = Key8.restore(file.read_bytes())
            times = bank.times()
            if arm == "rescan4693":
                images = [bank.image(i) for i in range(192)]
        if arm == "key8":
            vec = torch.from_numpy(bank.matrix()).to("cuda", dtype=torch.float32)
        else:
            chunks = []
            for i in range(0, len(images), 16):
                pixel = proc(
                    images=images[i : i + 16], return_tensors="pt"
                ).pixel_values.to("cuda", dtype=net.dtype)
                chunks.append(net.get_image_features(pixel_values=pixel).float())
            vec = torch.cat(chunks)
        scores = (text @ F.normalize(vec).T).cpu().numpy()[0]
        t2 = clock()
        selected = top16(times, scores, range(len(times)))
        idx = [times.index(t) for t in selected]
        rgb = (
            [bank.image(i) for i in idx] if arm == "key8" else [images[i] for i in idx]
        )
        end = clock()
        assert len(rgb) == 16 and all(im.size == (336, 196) for im in rgb)
        return {
            "ms": 1000 * (end - start),
            "text_ms": 1000 * (t1 - start),
            "match_ms": 1000 * (t2 - t1),
            "select_ms": 1000 * (end - t2),
            "selected": selected,
        }

    with torch.inference_mode():
        ordered = sorted(cases, key=digest)
        for arm in ARMS:
            measure(ordered[0], arm)
        for j, k in enumerate(ordered, 1):
            order = sorted(ARMS, key=lambda a, key=k: digest(key + "/" + a))
            results = {a: [] for a in ARMS}
            for start in range(4):
                for arm in order[start:] + order[:start]:
                    results[arm].append(measure(k, arm))
            write(folder / (k + ".json"), {"order": order, "results": results})
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": j,
                    "planned": 83,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    cases = read(out / "cases.json")
    metrics = {}
    durations = {}
    for arm in ARMS:
        stats = []
        for k, c in cases.items():
            records = read(out / "shards/s0" / (k + ".json"))["results"][arm]
            assert (
                len(records) == 4 and len({tuple(r["selected"]) for r in records}) == 1
            )
            stats.append(
                {
                    **{
                        field: float(np.mean([r[field] for r in records]))
                        for field in ("ms", "text_ms", "match_ms", "select_ms")
                    },
                    "different": records[0]["selected"] != c["expected"][arm],
                }
            )
        durations[arm] = np.array([r["ms"] for r in stats])
        metrics[arm] = {
            **{
                field: float(np.mean([r[field] for r in stats]))
                for field in ("ms", "text_ms", "match_ms", "select_ms")
            },
            "p50_p95": np.percentile(durations[arm], [50, 95]).tolist(),
            "changed": sum(r["different"] for r in stats),
        }
    draws = np.random.default_rng(1213).integers(83, size=(10000, 83))
    for a in ARMS[1:]:
        diff = durations[a] - durations["key8"]
        metrics[a]["extra_ms_95"] = np.quantile(
            diff[draws].mean(1), [0.025, 0.975]
        ).tolist()
    write(
        out / "report.json", {"at": reader.now(), "complete": True, "metrics": metrics}
    )
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--small", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), a.small.resolve())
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
