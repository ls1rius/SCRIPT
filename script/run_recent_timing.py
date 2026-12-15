"""Interleaved, same-device timing of immediate versus deferred visual indexing."""

import argparse
import hashlib
import os
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_recent_defer import (
    CAPS,
    HEADER,
    LIMIT,
    ORIG,
    DeferredRecent,
    freeze,
    read,
    reader,
    tape,
    top16,
    write,
)
from script_core.recent_key8 import RecentKey8
from script_core.sealed_index import decode

DESIGN = "92a23dde0212cf56e3228e8d62f243bf1923ba1a3c4a3dc3e98dddd3eca6cc12"
ENTRY = "script/run_recent_timing.py"
ARMS = ("I8", "D8", "I32", "D32")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def prepare(out, base):
    assert reader.sha(base / "design.json") == ORIG
    src = base / "gpu-8"
    cases = read(src / "cases.json")
    keys = sorted(cases, key=lambda k: cases[k]["n"])[5:7]
    assert [cases[k]["n"] for k in keys] == [4387, 4389]
    out.mkdir()
    (out / "tapes").mkdir()
    for k in keys:
        (out / "tapes" / k).symlink_to(base / (k + ".tape"))
    for w in CAPS:
        d = base / f"gpu-{w}"
        reader.clean.verify(d)
        assert read(d / "cases.json") == cases
        for k in keys:
            file = d / "shards/s0" / (k + ".json")
            assert file.is_file()
            write(out / f"{w}-{k}.json", read(file))
    write(out / "cases.json", {k: cases[k] for k in keys})
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "clip": read(src / "protocol.json")["clip"],
            "base": str(base),
        },
    )
    freeze(out, design=DESIGN)


def work(out, phases=(("E30", 0), ("L600", 570)), policy32="longest"):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    path = read(out / "protocol.json")["clip"]
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    def encode(images):
        nonlocal inputs
        inputs += len(images)
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    def text(stem):
        tok = proc(
            text=[stem],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        return F.normalize(net.get_text_features(**tok).float())

    def readout(x, stem):
        keys = F.normalize(torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32))
        scores = (text(stem) @ keys.T).cpu().numpy()[0]
        slots = list(x.entries.values())
        times = [HEADER.unpack_from(v)[0] / 1000 for v in slots]
        chosen = top16(times, scores, range(192))
        images = []
        for t in chosen:
            v = slots[times.index(t)]
            images.append(decode(v[8 : 8 + HEADER.unpack_from(v)[1]]))
        assert len(images) == 16
        return chosen

    result = {}
    with torch.inference_mode():
        for k, c in read(out / "cases.json").items():
            refs = {w: read(out / f"{w}-{k}.json") for w in CAPS}
            jobs = {c["n"]: []}
            for uid, q in c["asks"].items():
                for a, d in phases:
                    jobs.setdefault(q["start"] + d, []).append((uid, a, q["stem"]))
            states = {
                name: RecentKey8(w)
                if name[0] == "I"
                else DeferredRecent(w, policy32 if w == 32 else "longest", CAPS[w])
                for name in ARMS
                for w in [int(name[1:])]
            }
            rows = []
            inputs = 0
            with (out / "tapes" / k).open("rb") as f:
                warm = RecentKey8(8)
                for v in islice(tape(f), 192):
                    warm.push(v, encode)
                warm.flush(encode)
                readout(warm, next(iter(c["asks"].values()))["stem"])
                del warm
            with (out / "tapes" / k).open("rb") as f:
                stream = tape(f)
                for b in range(20):
                    end = c["n"] * (b + 1) // 20
                    batch = list(islice(stream, end - c["n"] * b // 20))
                    for idx in ORDERS[b % 4]:
                        name = ARMS[idx]
                        x = states[name]
                        ref = refs[int(name[1:])]
                        inputs = 0
                        latencies = []
                        times = 0.0
                        start = now()
                        for packet in batch:
                            x.push(packet, encode)
                            if x.n not in jobs:
                                continue
                            times += now() - start
                            obs = []
                            for j, (uid, a, stem) in enumerate(jobs[x.n]):
                                t0 = now()
                                if j == 0:
                                    x.flush(encode)
                                sel = readout(x, stem)
                                dt = now() - t0
                                times += dt
                                obs.append((uid, a, dt, sel))
                            if not obs:
                                t0 = now()
                                x.flush(encode)
                                times += now() - t0
                            for uid, a, dt, sel in obs:
                                assert sel == ref["rows"][uid][a]["times"]
                                latencies.append([uid, a, dt])
                            assert (
                                hashlib.sha256(x.dump()).hexdigest()
                                == ref["hashes"][f"{x.n}.bin"]
                            )
                            start = now()
                        times += now() - start
                        assert x.n == end and x.size <= LIMIT
                        rows.append(
                            {
                                "block": b,
                                "arm": name,
                                "seconds": times,
                                "reads": latencies,
                                "inputs": inputs,
                            }
                        )
                    write(
                        folder / "progress.json",
                        {
                            "at": reader.now(),
                            "video": k,
                            "blocks": b + 1,
                            "videos_done": len(result),
                        },
                    )
                assert next(stream, False) is False
            result[k] = rows
            write(folder / (k + ".json"), rows)
    write(
        folder / "device.json",
        {"device": os.environ["CUDA_VISIBLE_DEVICES"], "at": reader.now()},
    )


def report(out, expected_queries=36):
    reader.clean.verify(out)
    cases = read(out / "cases.json")
    folder = out / "shards/s0"
    data = {k: read(folder / (k + ".json")) for k in cases}
    report = {}
    for rows in data.values():
        assert [r["arm"] for r in rows] == [
            ARMS[i] for b in range(20) for i in ORDERS[b % 4]
        ]
    for name in ARMS:
        parts = {k: [r for r in rows if r["arm"] == name] for k, rows in data.items()}
        totals = {k: sum(x["seconds"] for x in v) for k, v in parts.items()}
        times = [t for rows in parts.values() for r in rows for _, _, t in r["reads"]]
        assert len(times) == expected_queries
        report[name] = {
            "video_seconds": totals,
            "seconds": sum(totals.values()),
            "inputs": sum(r["inputs"] for v in parts.values() for r in v),
            "queries": len(times),
            "median_ms": float(1000 * np.median(times)),
            "p95_ms": float(1000 * np.quantile(times, 0.95, method="higher")),
        }
        print(name, report[name])
    write(
        out / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "metrics": report,
            "device": read(folder / "device.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "work", "supervise", "report"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "report":
        report(root)
    else:
        work(root)
