"""Charge the same online stream for both ingest and on-demand retrieval."""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_schedule import prepare
from script.run_live_index import lists, read, reader, tape, write
from script.run_pack6_shift import seal
from script_core.equal_bytes import LIMIT, SMALL, transcode
from script_core.key_codec import pack
from script_core.long_memory import COUNT, load
from script_core.packed_stream import PackedStream
from script_core.packet_key8 import Key8, build_end
from script_core.packet_stream import PacketStream
from script_core.pooled_key8 import PooledKey8
from script_core.sealed_index import HEADER, decode

ENTRY = "script/run_pack6_cycle.py"
DESIGN = "9fc1b6083be3d5cfbf8fbedaab0c3e405c4c9caed56c8474695473d79fd5fdff"
ONCE = "0fa5a0ad6bdfed64af883683a19e752e2aa01ec8f244b5b532fab74eb0d0d6b1"
POOLED = "c1505b11e1a9902464c31bf9e0e4acdfdd50701ce7106b6376d1c2844fb33ab6"
ARMS = ["scan", "key8", "mix6"]


def serialized(x):
    return x.dump() if isinstance(x, PackedStream) else bytes(x.storage)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    once = reader.sha(out / "design.json") == ONCE
    pooled = reader.sha(out / "design.json") == POOLED
    arms = ["pool8", "key8", "mix6"] if pooled else ARMS
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    p = read(out / "protocol.json")
    net = (
        CLIPModel.from_pretrained(p["clip"], dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        p["clip"], local_files_only=True, use_fast=False
    )

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    def run(rec, a, stop=False):
        k = rec["key"]
        stems = list(read(out / "probes" / (k + ".json"))["questions"].values())
        checkpoints = {v["n"] for v in read(out / "ref/s0" / (k + ".json"))["probes"]}
        if once and not stop:
            assert len(checkpoints) == 25 and max(checkpoints) == rec["n"]
            checkpoints = {rec["n"]}
            stems = [stems[24 % len(stems)]]
        state = {
            "key8": Key8,
            "mix6": PackedStream,
            "scan": PacketStream,
            "pool8": PooledKey8,
        }[a]()
        dur = 0.0
        checks = []
        calls = 0
        peak = 0
        pressure = 0

        def record(images):
            nonlocal calls
            calls += len(images)
            return encode(images)

        def single(image):
            return record([image])[0]

        def pad(images):
            return record(images + [images[-1]] * (4 - len(images)))[: len(images)]

        def query(stem):
            start = now()
            q = proc(
                text=[stem], return_tensors="pt", truncation=True, max_length=77
            ).to("cuda")
            text = F.normalize(net.get_text_features(**q).float())
            if a in ("mix6", "pool8"):
                state.flush(pad if a == "mix6" else record)
                matrix = state.matrix()
            elif a == "key8":
                matrix = state.matrix()
            else:
                images = []
                for j in range(COUNT):
                    off = 4 + SMALL * j
                    size = HEADER.unpack_from(state.storage, off)[1]
                    images.append(decode(state.storage[off + 8 : off + 8 + size]))
                matrix = np.concatenate(
                    [record(images[j : j + 16]) for j in range(0, COUNT, 16)]
                )
            scores = (
                (
                    text
                    @ F.normalize(
                        torch.from_numpy(matrix).to("cuda", dtype=torch.float32)
                    ).T
                )
                .cpu()
                .numpy()
            )
            idx = lists(scores)[0].tolist()
            if a == "key8":
                rgb = [state.image(i) for i in idx]
            elif a in ("mix6", "pool8"):
                vs = list(state.entries.values())
                rgb = [decode(vs[j][8 : 8 + HEADER.unpack_from(vs[j])[1]]) for j in idx]
            else:
                rgb = [images[i] for i in idx]
            elapsed = now() - start
            assert len(rgb) == 16 and all(img.size == (336, 196) for img in rgb)
            return idx, elapsed

        with (out / "tapes" / k).open("rb") as f:
            now()
            for packet in tape(f):
                t = time.perf_counter()
                if a in ("mix6", "pool8"):
                    written, _ = state.push(packet, record)
                    pressure += int(0 < written < 4)
                elif a == "key8":
                    state.push(packet, single)
                else:
                    state.push(packet)
                dur += time.perf_counter() - t
                peak = max(
                    peak, state.size if a in ("mix6", "pool8") else len(state.storage)
                )
                if state.n in checkpoints:
                    before = calls
                    idx, elapsed = query(stems[len(checks) % len(stems)])
                    if a == "pool8":
                        peak = max(peak, state.size)
                        raw = state.dump()
                        state = PooledKey8.restore(raw)
                        assert state.dump() == raw
                    checks.append(
                        {
                            "n": state.n,
                            "read_s": elapsed,
                            "positions": idx,
                            "encodes": calls - before,
                        }
                    )
                    if stop:
                        return
        assert (
            state.n == rec["n"] and len(checks) == (1 if once else 25) and peak <= LIMIT
        )
        if a == "pool8":
            state = state.canonical()
        return {
            "arm": a,
            "pressure": pressure,
            "update_s": dur,
            "checks": checks,
            "peak": peak,
            "encodes": calls,
            "digest": hashlib.sha256(serialized(state)).hexdigest(),
        }

    done = 0
    with torch.inference_mode():
        for a in arms:
            run(p["captures"][0], a, True)
        for rec in p["captures"]:
            k = rec["key"]
            for turn in range(3):
                offset = (turn + int(once)) % 3
                for a in arms[offset:] + arms[:offset]:
                    result = run(rec, a)
                    write(folder / f"{k}.{turn}.{a}.json", result)
                    done += 1
                    write(
                        folder / "progress.json",
                        {
                            "at": reader.now(),
                            "planned": 18,
                            "completed": done,
                            "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                        },
                    )
            fixed = out / "fixed" / k
            if pooled:
                batched = build_end(fixed, lambda image: encode([image] * 4)[0])
                (folder / (k + ".pool8")).write_bytes(batched.storage)
            else:
                transcode(fixed, folder / (k + ".scan"))
            bank = build_end(fixed, lambda image: encode([image])[0])
            (folder / (k + ".key8")).write_bytes(bank.storage)
            _, _, images = load(fixed, True)
            codes = pack(
                np.concatenate([encode(images[i : i + 4]) for i in range(0, 192, 4)]),
                6,
                "mix",
            )
            seal(folder / (k + ".mix6"), bank, codes)


def report(out, prior, previous=None):
    pooled = reader.sha(out / "design.json") == POOLED
    arms = ["pool8", "key8", "mix6"] if pooled else ARMS
    reader.clean.verify(out)
    reader.clean.verify(prior)
    assert reader.sha(out / "design.json") == (
        POOLED if pooled else ONCE if previous else DESIGN
    )
    if previous:
        reader.clean.verify(previous)
        assert (
            reader.sha(previous / "design.json") == DESIGN
            and read(previous / "report.json")["complete"]
        )
    assert read(prior / "report.json")["complete"]
    folder = out / "shards/s0"
    results = {}
    for rec in read(out / "protocol.json")["captures"]:
        k = rec["key"]
        obj = results[k] = {}
        code = PackedStream.restore((folder / (k + ".mix6")).read_bytes()).codes()
        f = prior / "shards/s0" / (k + ".pad_sparse.npy")
        assert any(
            read(z).get("sha") == reader.sha(f) for z in f.parent.glob(k + ".*.json")
        )
        obj["canonical_vs_tape"] = int((code != np.load(f)[-1]).any(axis=1).sum())
        for a in arms:
            data = [read(folder / f"{k}.{j}.{a}.json") for j in range(3)]
            checks = data[0]["checks"]
            expected = reader.sha(folder / (k + "." + a))
            assert all(
                [(v["n"], v["positions"], v["encodes"]) for v in row["checks"]]
                == [(v["n"], v["positions"], v["encodes"]) for v in checks]
                for row in data
            )
            assert len({v["encodes"] for v in data}) == 1
            update = [v["update_s"] for v in data]
            readouts = [[z["read_s"] for z in v["checks"]] for v in data]
            reads = [sum(t) for t in readouts]
            obj[a] = {
                "update_s": update,
                "read_s": reads,
                "total_s": [x + y for x, y in zip(update, reads, strict=True)],
                "median_query_ms": (1000 * np.median(readouts, axis=1)).tolist(),
                "peak": max(v["peak"] for v in data),
                "encodes": data[0]["encodes"],
                "read_encodes": sum(v["encodes"] for v in checks),
                "match": [r["digest"] == expected for r in data],
            }
            if pooled:
                assert len({r["pressure"] for r in data}) == 1
                obj[a]["pressure"] = data[0]["pressure"]
                if a != "pool8":
                    other = read(previous / "shards/s0" / f"{k}.0.{a}.json")
                    obj[a]["previous_differences"] = sum(
                        x["positions"] != y["positions"]
                        for x, y in zip(checks, other["checks"], strict=True)
                    )
            elif previous:
                old = read(previous / "shards/s0" / f"{k}.0.{a}.json")
                assert len(checks) == 1 and checks[0]["n"] == old["checks"][-1]["n"]
                obj[a]["same_last"] = (
                    checks[0]["positions"] == old["checks"][-1]["positions"]
                )
                obj[a]["same_cache"] = data[0]["digest"] == old["digest"]
        print(k, obj)
    write(
        out / "report.json",
        {"at": reader.now(), "complete": True, "cases": results, "prior": str(prior)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(
            root,
            a.source.resolve(),
            design=POOLED if a.pooled else ONCE if a.previous else DESIGN,
        )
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
        report(root, a.prior.resolve(), a.previous.resolve() if a.previous else None)
