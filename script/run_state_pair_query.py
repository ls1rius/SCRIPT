"""Question-free state writers and object-based reading from closed banks."""

import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_state_pair import attributes
from script.run_key8 import CLIP, features, freeze, read, reader, write
from script_core.live_index import tape
from script_core.sealed_index import decode
from script_core.state_pair import BLOCK, PHASES, thumb
from script_core.state_pair_bank import SIZE, PairBank, validate

DESIGN = "741f82a4cebdbe4c33f9d83d786011dafdb6110691aff998056b0ef97d6a5b01"
ENTRY = "script/run_state_pair_query.py"
ARMS = ("learned", "motion", "center", "hash")
LEASE = 5120


def noun_prompt(noun):
    value = noun.split("_(")[0].replace("_", " ").strip()
    if not value:
        raise ValueError("noun")
    return "a photo of a " + value


def tasks(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    source = ROOT / cfg["source"]
    assert reader.sha(source / "report.json") == cfg["report"]
    queries = {}
    targets = {}
    for (k, p), a in attributes(source).items():
        noun = a["noun"]
        if not noun:
            continue
        queries.setdefault(k, {})[noun] = noun_prompt(noun)
        targets.setdefault(k, {}).setdefault(noun, []).append((p, a["uid_match"]))
    assert len(queries) == 128 and sum(map(len, queries.values())) == 797
    assert sum(len(v) for g in targets.values() for v in g.values()) == 3522
    return source, queries, targets


def motion(packets):
    u = thumb(packets[0]).astype(np.float32)
    v = thumb(packets[-1]).astype(np.float32)
    return float(abs(u - v).mean(2).reshape(4, 14, 4, 24).mean((1, 3)).mean())


def phase(k, b):
    return (
        int.from_bytes(hashlib.sha256(f"state1213/{k}/{b}".encode()).digest(), "big")
        % PHASES
    )


def one(job):
    src, d, k, info = job
    cv2.setNumThreads(1)
    path = src / "tapes" / (k + ".tape")
    assert reader.sha(path) == info["tape"]
    original = src / "replay" / (k + ".bank")
    assert reader.sha(original) == info["sha"]
    (d / "learned" / k).symlink_to(original.resolve())
    out = {"learned": info["sha"]}
    scorers = {
        "motion": motion,
        "center": lambda seq: float(validate(seq[0]) % BLOCK == 7),
        "hash": lambda seq: float(
            validate(seq[0]) % BLOCK == phase(k, validate(seq[0]) // BLOCK)
        ),
    }
    for m, scorer in scorers.items():
        b = PairBank()
        with path.open("rb") as f:
            for packet in tape(f):
                b.push(packet, scorer)
        dest = d / m / k
        dest.write_bytes(b.storage)
        assert dest.stat().st_size == SIZE and b.n == 540
        out[m] = reader.sha(dest)
        starts = [validate(a) for a, _ in PairBank.restore(dest.read_bytes()).read()]
        if m == "motion":
            result = np.load(src / "replay" / (k + ".npy"))
            assert (
                starts == (BLOCK * np.arange(30) + result[:, :, 1].argmax(1)).tolist()
            )
    return out


def prepare(root):
    src, jobs, _ = tasks(root)
    info = read(src / "replay.json")
    d = root / "gpu"
    for m in ARMS:
        (d / m).mkdir(parents=True)
    with ProcessPoolExecutor(6) as pool:
        meta = dict(
            zip(jobs, pool.map(one, [(src, d, k, info[k]) for k in jobs]), strict=True)
        )
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "lease": LEASE,
            "clip": str(CLIP),
            "n": len(jobs),
            "banks": meta,
        },
    )
    write(d / "queries.json", jobs)
    freeze(d, design=DESIGN)
    print("prepared", len(meta), flush=True)


def work(d, bank_type=PairBank, arms=ARMS):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    dest = d / "shards/s0"
    dest.mkdir(parents=True)
    cfg = read(d / "protocol.json")
    net = (
        CLIPModel.from_pretrained(
            cfg["clip"], torch_dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        cfg["clip"], local_files_only=True, use_fast=False
    )
    for i, (k, g) in enumerate(read(d / "queries.json").items()):
        out = {}
        for arm in arms:
            bank = bank_type.restore((d / arm / k).read_bytes())
            pairs = bank.read()
            images = [decode(p[8:]) for pair in pairs for p in pair]
            z = features(images, list(g.values()), net, proc, torch)
            assert z.shape == (len(g), 60)
            if not i and arm == "learned":
                assert np.array_equal(
                    z, features(images, list(g.values()), net, proc, torch)
                )
                write(dest / "gate.json", {"uid": k, "repeat": True})
            out[arm] = {"starts": [validate(a) for a, b in pairs], "scores": z.tolist()}
        write(dest / (k + ".json"), {"nouns": list(g), "result": out})
        write(
            dest / "progress.json",
            {
                "at": reader.now(),
                "planned": 128,
                "completed": i + 1,
                "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        work(d)
