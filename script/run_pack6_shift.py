"""Test exact invariance to partial-batch boundaries on real retained frames."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import Key8, freeze, read, reader, top16, write
from script_core.equal_bytes import SMALL
from script_core.key_codec import pack, unpack
from script_core.long_memory import load
from script_core.packed_stream import (
    COUNT,
    ROOM,
    PackedStream,
    spread,
)

ENTRY = "script/run_pack6_shift.py"
DESIGN = "ddb786b8e05e10f47c7e9355956ffeed42052b0ca5941e4a9a9904fc31100081"
SETS = {"A": (192, False), "B": (13, False), "C": (13, True), "D": (7, True)}


def groups(n, cut, pad):
    if n <= 0 or cut <= 0:
        raise ValueError("invalid partition")
    for left in range(0, n, cut):
        last = min(left + cut, n)
        for i in range(left, last, 4):
            idx = list(range(i, min(last, i + 4)))
            yield idx + ([idx[-1]] * (4 - len(idx)) if pad else []), len(idx)


def prepare(out, src, prior):
    reader.clean.verify(src / "gpu")
    reader.clean.verify(prior)
    assert (
        read(src / "report.json")["complete"]
        and read(prior / "report.json")["complete"]
    )
    base = src / "gpu"
    p = read(base / "protocol.json")
    builds = read(base / "shards/s0/builds.json")
    out.mkdir()
    (out / "data").mkdir()
    for k in p["keys"]:
        file = base / "shards/s0" / (k + ".key8")
        assert reader.sha(file) == builds[k]["sha"]
        (out / "data" / (k + ".key8")).symlink_to(file)
        (out / "data" / (k + ".original")).symlink_to(
            base / "source" / (k + ".original")
        )
    for rec in read(prior / "protocol.json")["captures"]:
        k = rec["key"]
        f = prior / "shards/s0" / (k + ".pad_sparse.npy")
        assert any(
            read(z)["sha"] == reader.sha(f)
            for z in f.parent.glob(k + ".*.json")
            if "sha" in read(z)
        )
        (out / "data" / (k + ".npy")).symlink_to(f)
    write(out / "queries.json", read(base / "queries.json"))
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "clip": p["clip"],
            "prior": str(prior),
        },
    )
    freeze(out, design=DESIGN)


def seal(path, bank, codes):
    x = PackedStream()
    x.n = bank.n
    for j, (i, c) in enumerate(zip(spread(x.n, COUNT), codes, strict=True)):
        a = 4 + j * SMALL
        packet = bytes(bank.storage[a : a + ROOM])
        x.entries[i] = packet + c.tobytes()
    path.write_bytes(x.dump())
    restored = PackedStream.restore(path.read_bytes())
    assert x.dump() == restored.dump() and np.array_equal(restored.codes(), codes)
    return hashlib.sha256(
        b"".join(v[:ROOM] for v in restored.entries.values())
    ).hexdigest()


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
            bank = Key8.restore((out / "data" / (k + ".key8")).read_bytes())
            n, times, images = load(out / "data" / (k + ".original"), True)
            assert times == bank.times() and n == bank.n and len(images) == COUNT
            features = {}
            codes = {}
            counts = {}
            for a, (cut, pad) in SETS.items():
                raw = []
                total = 0
                for idx, keep in groups(COUNT, cut, pad):
                    t = proc(
                        images=[images[i] for i in idx], return_tensors="pt"
                    ).pixel_values.to("cuda", dtype=net.dtype)
                    raw.append(
                        net.get_image_features(pixel_values=t)[:keep].cpu().numpy()
                    )
                    total += len(idx)
                features[a] = np.concatenate(raw)
                assert (
                    features[a].shape == (COUNT, 768)
                    and features[a].dtype == np.float16
                )
                codes[a] = pack(features[a], 6, "mix")
                counts[a] = total
            dest = folder / (k + ".packed")
            digest = seal(dest, bank, codes["A"])
            f = out / "data" / (k + ".npy")
            tape_delta = (
                int(np.any(np.load(f)[-1] != codes["A"], axis=1).sum())
                if f.exists()
                else None
            )
            t = proc(
                text=list(qs.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(net.get_text_features(**t).float())
            choices = {}
            diffs = {}
            for a in SETS:
                vec = F.normalize(
                    torch.from_numpy(unpack(codes[a], 6, "mix")).to("cuda")
                )
                scores = (text @ vec.T).cpu().numpy()
                assert scores.shape == (len(qs), COUNT) and np.isfinite(scores).all()
                choices[a] = [top16(times, s, range(COUNT)) for s in scores]
                diffs[a] = {
                    "fp16": int(
                        np.any(
                            features[a].view(np.uint16)
                            != features["A"].view(np.uint16),
                            axis=1,
                        ).sum()
                    ),
                    "packed": int(np.any(codes[a] != codes["A"], axis=1).sum()),
                    "bytes": int((codes[a] != codes["A"]).sum()),
                }
            write(
                folder / (k + ".json"),
                {
                    "sha": reader.sha(dest),
                    "digest": digest,
                    "tape_delta": tape_delta,
                    "diffs": diffs,
                    "choices": choices,
                    "counts": counts,
                    "uids": list(qs),
                },
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": pos,
                    "planned": 83,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    src = Path(read(out / "protocol.json")["source"])
    folder = out / "shards/s0"
    archived = {
        u: q["selections"]["key8"]
        for part in sorted(src.glob("part-*"))
        for qs in read(part / "queries.json").values()
        for u, q in qs.items()
    }
    assert len(archived) == 1274
    tapes = {}
    overlap = {a: [] for a in [*SETS, "key8"]}
    records = []
    for k, qs in read(out / "queries.json").items():
        rec = read(folder / (k + ".json"))
        records.append(rec)
        file = folder / (k + ".packed")
        assert reader.sha(file) == rec["sha"] and rec["uids"] == list(qs)
        state = PackedStream.restore(file.read_bytes())
        assert not state.pending
        bank = Key8.restore((out / "data" / (k + ".key8")).read_bytes())
        assert bank.n == state.n
        data = b"".join(v[:ROOM] for v in state.entries.values())
        assert data == b"".join(
            bank.storage[4 + i * SMALL : 4 + i * SMALL + ROOM] for i in range(COUNT)
        )
        assert hashlib.sha256(data).hexdigest() == rec["digest"]
        if rec["tape_delta"] is not None:
            tapes[k] = rec["tape_delta"]
        for i, u in enumerate(qs):
            for a, matches in overlap.items():
                candidate = archived[u] if a == "key8" else rec["choices"][a][i]
                assert (
                    len(candidate) == 16
                    and sorted(set(candidate)) == candidate
                    and set(candidate) <= set(bank.times())
                )
                matches.append(len(set(rec["choices"]["A"][i]) & set(candidate)))
    available = {p.stem for p in (out / "data").glob("*.npy")}
    assert len(available) == 2 and set(tapes) == available.intersection(
        read(out / "queries.json")
    )
    assert len(records) == 83 and len(overlap["A"]) == 1274
    totals = {}
    for a, v in overlap.items():
        totals[a] = {
            "changed": sum(t != 16 for t in v),
            "mean_shared": float(np.mean(v)),
        }
        if a in SETS:
            totals[a].update(
                {
                    key: sum(r["diffs"][a][key] for r in records)
                    for key in ("packed", "fp16", "bytes")
                },
                inputs=sum(r["counts"][a] for r in records),
            )
    same = all(totals[a]["changed"] == totals[a]["packed"] == 0 for a in ["C", "D"])
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "exact": same,
            "totals": totals,
            "tapes": tapes,
        },
    )
    print(totals, same, tapes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), a.prior.resolve())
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
