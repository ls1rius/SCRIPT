"""Build fixed-budget per-image int8 keys and score retrieval after closing caches."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_long_reader import CLIP, features, read, reader, write
from script_core.capacity_curve import top16
from script_core.live_index import tape
from script_core.long_memory import COUNT
from script_core.online_retention import spread
from script_core.packet_key8 import Key8, build_end

ENTRY = "script/run_key8.py"
DESIGN = "91cdfaeb56820f035387420addff7a7ffa8b1a3e5734aec8831f9848c5f45055"


def freeze(out, design=DESIGN):
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    assert reader.sha(out / "design.json") == design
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


def prepare(out, source, live):
    reader.clean.verify(live)
    out.mkdir()
    (out / "source").mkdir()
    captures = read(live / "protocol.json")["captures"]
    for rec in captures:
        key = rec["key"]
        for sub, expected, suffix in [
            ("fixed", rec["fixed"], ".original"),
            ("tapes", rec["sha"], ".tape"),
        ]:
            path = live / sub / key
            assert reader.sha(path) == expected
            (out / "source" / (key + suffix)).symlink_to(path)
    queries = {}
    for part in sorted(source.glob("part-*")):
        reader.clean.verify(part)
        for key, qs in read(part / "queries.json").items():
            assert key not in queries
            (out / "source" / (key + ".original")).symlink_to(
                part / "data" / (key + ".original")
            )
            queries[key] = {uid: q["query"] for uid, q in qs.items()}
    assert len(queries) == 83 and sum(map(len, queries.values())) == 1274
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "clip": str(CLIP),
            "source": str(source),
            "keys": list(queries),
            "captures": captures,
        },
    )
    write(out / "queries.json", queries)
    freeze(out)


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
            spec["clip"], torch_dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        spec["clip"], local_files_only=True, use_fast=False
    )
    calls = 0

    def encode(image):
        nonlocal calls
        x = proc(images=[image], return_tensors="pt").pixel_values.to(
            "cuda", dtype=model.dtype
        )
        calls += 1
        return model.get_image_features(pixel_values=x)[0].cpu().numpy()

    def log(stage, j, k):
        write(
            folder / "progress.json",
            {
                "at": reader.now(),
                "stage": stage,
                "completed": j,
                "planned": k,
                "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
            },
        )

    with torch.inference_mode():
        checks = {}
        for rec in spec["captures"]:
            k = rec["key"]
            online = Key8()
            before = calls
            t0 = time.perf_counter()
            with (out / "source" / (k + ".tape")).open("rb") as f:
                for n, p in enumerate(tape(f), 1):
                    accepted = online.push(p, encode)
                    assert accepted == (p is not None)
                    if n % 300 == 0:
                        online = Key8.restore(bytes(online.storage))
            elapsed = time.perf_counter() - t0
            assert calls - before == rec["accepted"] and n == rec["n"]
            saved = build_end(out / "source" / (k + ".original"), encode)
            assert online.storage == saved.storage
            checks[k] = {
                "bytes": len(saved.storage),
                "admissions": rec["accepted"],
                "n": n,
                "seconds": elapsed,
                "match": True,
            }
            write(folder / "checks.json", checks)
            log("replay", len(checks), 2)
        builds = {}
        for j, k in enumerate(spec["keys"], 1):
            before = calls
            bank = build_end(out / "source" / (k + ".original"), encode)
            dest = folder / (k + ".key8")
            dest.write_bytes(bank.storage)
            assert calls - before == COUNT
            builds[k] = {
                "n": bank.n,
                "sha": reader.sha(dest),
                "bytes": dest.stat().st_size,
            }
            log("build", j, len(spec["keys"]))
        write(folder / "builds.json", builds)
        del bank
        queries = read(out / "queries.json")
        for j, (k, qs) in enumerate(queries.items(), 1):
            bank = Key8.restore((folder / (k + ".key8")).read_bytes())
            t = proc(
                text=list(qs.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(model.get_text_features(**t).float())
            keys = F.normalize(
                torch.from_numpy(bank.matrix()).to("cuda", dtype=torch.float32)
            )
            scores = (text @ keys.T).cpu().numpy()
            images = [bank.image(i) for i in range(COUNT)]
            alt = features(images, list(qs.values()), model, proc, torch)
            assert np.isfinite(scores).all() and scores.shape == alt.shape == (
                len(qs),
                COUNT,
            )
            write(
                folder / (k + ".json"),
                {
                    "uids": list(qs),
                    "times": bank.times(),
                    "key8": scores.tolist(),
                    "rescan4693": alt.tolist(),
                },
            )
            log("retrieval", j, len(queries))


def report(out):
    reader.clean.verify(out)
    folder = out / "shards/s0"
    checks = read(folder / "checks.json")
    builds = read(folder / "builds.json")
    queries = read(out / "queries.json")
    assert len(checks) == 2 and all(r["match"] for r in checks.values())
    counts = np.zeros(max(r["n"] for r in builds.values()) + 1, dtype=int)
    for n in range(1, len(counts)):
        counts[n] = counts[n - 1] + int(n - 1 in spread(n, COUNT))
    overlaps = []
    for k, v in builds.items():
        path = folder / (k + ".key8")
        assert reader.sha(path) == v["sha"]
        bank = Key8.restore(path.read_bytes())
        item = read(folder / (k + ".json"))
        assert item["times"] == bank.times() and item["uids"] == list(queries[k])
        for a, b in zip(item["key8"], item["rescan4693"], strict=True):
            picks = [set(top16(item["times"], s, range(COUNT))) for s in [a, b]]
            overlaps.append(len(picks[0] & picks[1]))
    assert len(overlaps) == 1274 and len(builds) == 83
    result = {
        "at": reader.now(),
        "complete": True,
        "checks": checks,
        "shared": float(np.mean(overlaps)),
        "same": overlaps.count(16),
        "logical_admissions": int(sum(counts[v["n"]] for v in builds.values())),
        "end_replay": len(builds) * COUNT,
    }
    write(out / "report.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--live", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), a.live.resolve())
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
