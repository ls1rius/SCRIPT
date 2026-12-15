"""Replay dense and end-only admissions and check archived four-image int8 retrieval."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_factor import Key8, freeze, read, reader, top16, write
from script_core.delay_protocol import profile
from script_core.live_index import tape
from script_core.pooled_key8 import COUNT, LIMIT, ROOM, SMALL, PooledKey8

ENTRY = "script/run_pool8_extension.py"


def prepare(out, src, batch):
    study = out.parent
    reader.clean.verify(src)
    assert read(src / "report.json")["exact"]
    p = read(src / "protocol.json")
    qs = read(src / "queries.json")
    rows = read(study / (batch + ".captures.json"))
    assert (
        len(rows)
        == len({r["key"] for r in rows})
        == dict(profile(study, "capture").chunks)[batch]
    )
    out.mkdir()
    (out / "data").mkdir()
    cases = {}
    for r in rows:
        k = r["key"]
        f = study / (k + ".tape")
        assert r["batch"] == batch and reader.sha(f) == r["sha"]
        (out / "data" / (k + ".tape")).symlink_to(f)
        (out / "data" / (k + ".key8")).symlink_to(src / "data" / (k + ".key8"))
        prior = read(src / "shards/s0" / (k + ".json"))
        assert prior["uids"] == list(qs[k])
        cases[k] = {
            "stems": list(qs[k].values()),
            "times": prior["choices"]["i4"],
            "uids": prior["uids"],
        }
    write(out / "cases.json", cases)
    write(
        out / "protocol.json",
        {"at": reader.now(), "source": str(src), "captures": rows, "clip": p["clip"]},
    )
    freeze(out, design=profile(study, "capture").capture)


def replay(path, rec, frequent, encode):
    x = PooledKey8()
    inputs = lost = pressure = peak = read_cost = queries = 0

    def counted(images):
        nonlocal inputs
        assert len(images) == 4
        inputs += 4
        return encode(images)

    committed = 0
    with path.open("rb") as stream:
        for packet in tape(stream):
            written, dropped = x.push(packet, counted)
            pressure += int(0 < written < 4)
            committed += written
            lost += dropped
            peak = max(peak, x.size)
            if x.n == rec["n"] or (frequent and (x.n == 192 or x.n % 300 == 0)):
                queries += 1
                raw = x.dump()
                x = PooledKey8.restore(raw)
                assert x.dump() == raw
                before = inputs
                committed += x.flush(counted)
                read_cost += inputs - before
                peak = max(peak, x.size)
    assert x.n == rec["n"] and committed + lost == rec["accepted"] and peak <= LIMIT
    assert queries == (len({192, *range(300, x.n, 300), x.n}) if frequent else 1)
    return x, {
        "peak": peak,
        "lost": lost,
        "pressure": pressure,
        "inputs": inputs,
        "queries": queries,
        "read": read_cost,
        "digest": hashlib.sha256(x.dump()).hexdigest(),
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
    p = read(out / "protocol.json")
    cases = read(out / "cases.json")
    net = (
        CLIPModel.from_pretrained(p["clip"], dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        p["clip"], local_files_only=True, use_fast=False
    )

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    with torch.inference_mode():
        for i, rec in enumerate(p["captures"], 1):
            k = rec["key"]
            case = cases[k]
            y = Key8.restore((out / "data" / (k + ".key8")).read_bytes())
            result = {}
            for flag in (True, False):
                state, r = replay(out / "data" / (k + ".tape"), rec, flag, encode)
                bank = state.canonical()
                assert bank.times() == y.times() and bank.n == y.n
                r["jpeg_changes"] = sum(
                    bank.storage[4 + j * SMALL : 4 + j * SMALL + ROOM]
                    != y.storage[4 + j * SMALL : 4 + j * SMALL + ROOM]
                    for j in range(COUNT)
                )
                tok = proc(
                    text=case["stems"],
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=77,
                ).to("cuda")
                text = F.normalize(net.get_text_features(**tok).float())
                matrix = F.normalize(
                    torch.from_numpy(state.matrix()).to("cuda", dtype=torch.float32)
                )
                scores = (text @ matrix.T).cpu().numpy()
                assert np.isfinite(scores).all()
                r["selected"] = [top16(bank.times(), s, range(COUNT)) for s in scores]
                r["changes"] = sum(
                    s != t for s, t in zip(r["selected"], case["times"], strict=True)
                )
                result["frequent" if flag else "once"] = r
            write(folder / (k + ".json"), result)
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": i,
                    "planned": len(cases),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


def report(out):
    reader.clean.verify(out)
    assert profile(out, "capture") == profile(out.parent, "capture")
    cases = read(out / "cases.json")
    records = read(out / "protocol.json")["captures"]
    data = {k: read(out / "shards/s0" / (k + ".json")) for k in cases}
    stats = {
        "videos": len(data),
        "arrivals": sum(r["n"] for r in records),
        "admissions": sum(r["accepted"] for r in records),
        "questions": sum(len(q["times"]) for q in cases.values()),
        "state_changes": sum(
            r["once"]["digest"] != r["frequent"]["digest"] for r in data.values()
        ),
    }
    for a in ("frequent", "once"):
        for k, r in data.items():
            assert r[a]["changes"] == sum(
                s != t for s, t in zip(r[a]["selected"], cases[k]["times"], strict=True)
            )
        stats[a] = {
            t: sum(r[a][t] for r in data.values())
            for t in (
                "inputs",
                "queries",
                "pressure",
                "lost",
                "read",
                "changes",
                "jpeg_changes",
            )
        }
        stats[a]["peak"] = max(r[a]["peak"] for r in data.values())
    assert max(stats[a]["peak"] for a in ("frequent", "once")) <= LIMIT
    write(out / "report.json", {"at": reader.now(), "complete": True, "stats": stats})
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--batch", choices=["014", "007", "011", "010"])
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), a.batch)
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
