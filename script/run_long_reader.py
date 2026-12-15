"""LVBench after one bounded pass, independent questions, no subtitles or audio."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.run_online_pilot import read, reader, write
from script_core.long_memory import CAPACITY, choose, interval, load
from script_core.nested_memory import load_nested
from script_core.variable_memory import unpack

ENTRY = "script/run_long_reader.py"
CLIP = reader.MODEL.parent.parent / "openai--clip-vit-large-patch14"
ARMS = ["raw16", "compressed", "top", "strat", "text", "ref16"]
LEASE = 24576


def prepare(series, keys, out):
    if out.exists() or not keys or len(keys) != len(set(keys)):
        raise ValueError(out)
    records = {
        r["key"]: r
        for r in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    rows = {}
    gold = {}
    diagnostics = {}
    paths = []
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    variable = []
    nested_keys = []
    for key in keys:
        folder = out / "states" / key
        meta = read(folder / "metadata.json")
        assert meta["key"] == key
        variable.append({"time.bin", "novel.bin"} <= set(meta["hashes"]))
        if "nested" in meta:
            if reader.sha(folder / "nested.mem") != meta["nested"]["sha256"]:
                raise ValueError("nested state changed")
            paths.append(folder / "nested.mem")
            nested_keys.append(key)
        for f, digest in meta["hashes"].items():
            if reader.sha(folder / f) != digest:
                raise ValueError(key)
            paths.append(folder / f)
        paths.append(folder / "metadata.json")
        _, times, _ = load(folder / "compressed.bin", True)
        rows[key] = {}
        for q in records[key]["qa"]:
            uid = str(q["uid"])
            assert uid.isnumeric() and uid not in gold and q["answer"] in "ABCD"
            question = q["question"].split("(A)")[0].strip()
            assert question and "(D)" in q["question"]
            rows[key][uid] = {"prompt": q["question"], "query": question}
            bounds = interval(q["time_reference"])
            if bounds and bounds[0] > meta["seconds"]:
                bounds = None
            gold[uid] = {
                "video": key,
                "answer": q["answer"],
                "types": q["question_type"],
                "bounds": bounds,
            }
            # Privileged positive control, stored separately and never used in ranking.
            if bounds:
                mid = sum(bounds) / 2
                diagnostics[uid] = sorted(
                    sorted(range(len(times)), key=lambda i: abs(times[i] - mid))[:16]
                )
    plan = {
        "at": reader.now(),
        "method": "lvbench-online-v1",
        "keys": keys,
        "arms": ARMS,
        "questions": len(gold),
        "model": str(reader.MODEL_7B),
        "clip": str(CLIP),
        "byte_limit": CAPACITY,
        "read_images": 16,
        "primary": ["strat", "compressed"],
        "secondary": [
            ["strat", "top"],
            ["compressed", "raw16"],
            ["strat", "raw16"],
            ["top", "compressed"],
            ["raw16", "text"],
            ["ref16", "compressed"],
        ],
        "notes": "No QA at write time. All questions asked at the end of each video. Retrieval uses question stem alone, query-time CLIP keys. Fixed slot count. ref16 is a privileged interval midpoint control. No reference for malformed/missing spans. Aggregate paired differences by video.",
    }
    if any(variable):
        if not all(variable):
            raise ValueError("Mixed writer versions")
        plan["arms"] = [*ARMS, "time", "novel"]
        plan["secondary"].extend(
            [["novel", "time"], ["time", "strat"], ["novel", "strat"]]
        )
        plan["variable"] = (
            "Same byte cap, same JPEG encoding. Actual lengths charged, including 84-byte luma descriptor per frame. Evict minimum product of adjoining gaps, optionally scaled by transient change. Same stratified reader. Primary within this follow-up is novel vs time."
        )
    if nested_keys:
        plan["arms"] = [*plan["arms"], "nested"]
        plan["nested_keys"] = nested_keys
        plan["secondary"].append(["nested", "strat"])
        manifest = series / "nested-study.json"
        if (
            reader.sha(manifest)
            != "4af774de44c2eab9def0dd55ec53b76c85f1853bc759e112fb6d2fda00928171"
        ):
            raise ValueError("nested protocol changed")
        shutil.copyfile(manifest, out / manifest.name)
        paths.append(out / manifest.name)
    for f, obj in [
        ("protocol", plan),
        ("queries", rows),
        ("evaluation", gold),
        ("diagnostic", diagnostics),
    ]:
        p = out / (f + ".json")
        write(p, obj)
        paths.append(p)
    for d in ("script", "script_core"):
        for src in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            paths.append(dest)
    write(
        out / "frozen_hashes.json",
        {str(p.relative_to(out)): reader.sha(p) for p in paths},
    )


def features(images, queries, net, proc, torch):
    import torch.nn.functional as F

    with torch.inference_mode():
        visual = []
        for j in range(0, len(images), 16):
            x = proc(images=images[j : j + 16], return_tensors="pt").pixel_values.to(
                "cuda", dtype=net.dtype
            )
            visual.append(net.get_image_features(pixel_values=x).float())
        visual = F.normalize(torch.cat(visual))
        token = proc(
            text=queries,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        text = F.normalize(net.get_text_features(**token).float())
        sim = (text @ visual.T).cpu().numpy()
    assert sim.shape == (len(queries), len(images)) and np.isfinite(sim).all()
    return sim


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    import torch
    from transformers import CLIPModel, CLIPProcessor

    folder = out / "shards/s0"
    folder.mkdir(parents=True, exist_ok=False)
    plan = read(out / "protocol.json")
    rows = read(out / "queries.json")
    reader.MODEL = Path(plan["model"])
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    model.letters = model.letters[:4]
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
    diagnostics = read(out / "diagnostic.json")
    done = 0
    for key, qs in rows.items():
        t0 = time.monotonic()
        path = out / "states" / key
        n, raw_t, raw = load(path / "raw.bin", False)
        m, times, compressed = load(path / "compressed.bin", True)
        assert n == m
        idx = [times.index(t) for t in raw_t]
        sim = features(compressed, [q["query"] for q in qs.values()], net, proc, torch)
        write(
            folder / f"{key}.retrieval.json",
            {
                "scores": sim.tolist(),
                "uids": list(qs),
                "read_and_clip_s": time.monotonic() - t0,
            },
        )
        banks = {}
        extra = ["time", "novel"] if "variable" in plan else []
        if key in plan.get("nested_keys", []):
            extra.append("nested")
        if extra:
            for name in extra:
                start = time.monotonic()
                if name == "nested":
                    count, bank_times, bank_images = load_nested(path / "nested.mem")
                    assert set(times) <= set(bank_times)
                else:
                    count, bank_times, bank_images = unpack(path / (name + ".bin"))
                assert count == n
                relevance = features(
                    bank_images, [q["query"] for q in qs.values()], net, proc, torch
                )
                banks[name] = (bank_times, bank_images, relevance)
                write(
                    folder / f"{key}.{name}.retrieval.json",
                    {
                        "scores": relevance.tolist(),
                        "times": bank_times,
                        "uids": list(qs),
                        "read_and_clip_s": time.monotonic() - start,
                    },
                )
        for qi, ((uid, q), scores) in enumerate(zip(qs.items(), sim)):
            choices = dict(raw16=idx, compressed=idx, **choose(scores, times), text=[])
            for name, (bank_times, _, relevance) in banks.items():
                choices[name] = choose(relevance[qi], bank_times)["strat"]
            if uid in diagnostics:
                choices["ref16"] = diagnostics[uid]
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            cache = {}
            results = {}
            for arm, indices in choices.items():
                assert (
                    len(indices) == (0 if arm == "text" else 16)
                    and sorted(set(indices)) == indices
                )
                clock, source, _ = banks.get(arm, (times, compressed, None))
                frames = [{"time": f"{clock[j]:.3f}"} for j in indices]
                images = raw if arm == "raw16" else [source[j] for j in indices]
                ck = (
                    arm if arm in banks or arm == "raw16" else "compressed",
                    tuple(indices),
                )
                if ck in cache:
                    results[arm] = dict(cache[ck], seconds=None)
                    continue
                start = time.monotonic()
                res = model.letters_of(final, frames, images)
                res.update(
                    seconds=time.monotonic() - start, times=[clock[j] for j in indices]
                )
                assert (
                    len(res["raw"]) == 4
                    and np.isfinite(res["raw"]).all()
                    and res["image_tokens"] == 84 * len(images)
                )
                if done == 0 and arm == "raw16":
                    repeat = model.letters_of(final, frames, images)
                    assert np.max(np.abs(np.subtract(repeat["raw"], res["raw"]))) < 0.05
                results[arm] = cache[ck] = res
            write(folder / f"{uid}.json", results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": plan["questions"],
                    "key": key,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
            print(done, key, uid, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--series", type=Path)
    ap.add_argument("--keys", nargs="+")
    ap.add_argument("--gpu", choices=["0123", "01", "02", "13"])
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.series.resolve(), a.keys, out)
    elif a.cmd == "supervise":
        if not a.gpu:
            ap.error("pass --gpu")
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(out, list(a.gpu))
    elif a.cmd == "work":
        work(out)
    else:
        from script.report_long_memory import report

        write(out / "report.json", report([out]))


if __name__ == "__main__":
    main()
