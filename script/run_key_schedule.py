"""Paired, byte-checked replay of two key schedulers, allowing 31 deferred keys."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_live_index import (
    LiveIndex,
    check_last,
    lists,
    read,
    reader,
    tape,
    write,
)
from script_core.key_schedule import arrivals, simulate
from script_core.long_memory import CAPACITY

ENTRY = "script/run_key_schedule.py"
DESIGN = "e84d43f83c7a0a62677d73e24f7513bf9b88787c4d312e63e214894a5d846a86"
POLICIES = ["durable", "old"]


def prepare(out, src, *, design=DESIGN):
    reader.clean.verify(src)
    assert reader.sha(out.parent / "design.json") == design and not out.exists()
    out.mkdir()
    plan = read(src / "protocol.json")
    plan.update(source=str(src), at=reader.now(), schedule_design=design)
    write(out / "protocol.json", plan)
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    files = []
    for sub in ["probes", "fixed", "tapes", "shards"]:
        (out / ("ref" if sub == "shards" else sub)).symlink_to(
            src / sub, target_is_directory=True
        )
    for rec in plan["captures"]:
        k = rec["key"]
        files.extend(
            [
                out / "tapes" / k,
                out / "fixed" / k,
                out / "probes" / (k + ".json"),
                out / "ref/s0" / (k + ".json"),
            ]
        )
    for sub in ["script", "script_core"]:
        for f in (ROOT / sub).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files += list(out.glob("*.json")) + list((out / "runtime").rglob("*.py"))
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def run_one(out, rec, policy, encode, sim):
    key = rec["key"]
    reference = read(out / "ref/s0" / (key + ".json"))
    probes = {p["n"]: p for p in reference["probes"]}
    assert all(p["differences"] == 0 for p in probes.values())
    state = LiveIndex()
    curve = []
    checks = []
    dropped = total = 0

    def count(images):
        nonlocal total
        total += len(images)
        return encode(images)

    with (out / "tapes" / key).open("rb") as f:
        for buf in tape(f):
            cost, drop = state.push(buf, count, allowance=31, policy=policy)
            dropped += drop
            curve.append([state.n, state.size, len(state.pending), cost, drop])
            if state.n in probes:
                before = state.dump()
                restored = LiveIndex.restore(before)
                y = lists(sim(restored.retrieve_keys(count)))
                assert before == restored.dump()
                ref = probes[state.n]["selected"]
                checks.append(
                    {
                        "n": state.n,
                        "queries": len(ref),
                        "selected": y.tolist(),
                        "mismatches": int((np.array(ref) != y).any(axis=1).sum()),
                        "extra": 16 * ((len(state.pending) + 15) // 16),
                    }
                )
    drift = check_last(
        state,
        out / "fixed" / key,
        checks,
        read(out / "probes" / (key + ".json"))["reference_scores"],
    )
    assert len(curve) == rec["n"] and len(checks) == len(probes)
    writes = sum(r[3] for r in curve)
    assert writes + sum(p["extra"] for p in checks) == total
    return {
        "curve": curve,
        "probes": checks,
        "total": total,
        "write": writes,
        "archived_mismatches": drift,
        "dropped": dropped,
    }


def work(out, *, runner=run_one, policies=POLICIES):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise RuntimeError("use supervisor")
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

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=model.dtype
        )
        return model.get_image_features(pixel_values=pixels).cpu().numpy()

    done = 0
    with torch.inference_mode():
        for rec in spec["captures"]:
            k = rec["key"]
            stems = read(out / "probes" / (k + ".json"))["questions"]
            tok = proc(
                text=list(stems.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(model.get_text_features(**tok).float())

            def sim(y, q=text):
                return (
                    (
                        q
                        @ F.normalize(
                            torch.from_numpy(y).to("cuda", dtype=torch.float32)
                        ).T
                    )
                    .cpu()
                    .numpy()
                )

            for p in policies:
                x = runner(out, rec, p, encode, sim)
                write(folder / (k + "." + p + ".json"), x)
                done += 1
                write(
                    folder / "progress.json",
                    {
                        "at": reader.now(),
                        "planned": len(policies) * len(spec["captures"]),
                        "completed": done,
                        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                    },
                )


def report(out):
    reader.clean.verify(out)
    summary = {}
    for rec in read(out / "protocol.json")["captures"]:
        k = rec["key"]
        data = {}
        for p in POLICIES:
            d = read(out / "shards/s0" / (k + "." + p + ".json"))
            mat = np.array(d["curve"])
            assert mat[:, 1].max() <= CAPACITY
            if not d["dropped"] and max(mat[:, 2]) <= 31:
                events = arrivals(rec["n"], 192)
                for n, c, m, _ in simulate(events, 192, 31, 16, p):
                    assert mat[n - 1, 2] == m and mat[:n, 3].sum() == c
            data[p] = {
                "max_bytes": int(mat[:, 1].max()),
                "max_pending": int(mat[:, 2].max()),
                "updates": d["write"],
                "query": d["total"] - d["write"],
                "total": d["total"],
                "drops": d["dropped"],
                "probes": sum(i["queries"] for i in d["probes"]),
                "changed": sum(i["mismatches"] for i in d["probes"]),
                "end_changed": d["archived_mismatches"],
            }
        summary[k] = data
    write(out / "report.json", {"at": reader.now(), "all": summary})
    print(summary)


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
