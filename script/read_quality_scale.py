"""Replicate three fixed 1 MiB banks with an independently scored 32B reader."""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import freeze, read, reader, write
from script_core.adaptive_quality import UniformBank
from script_core.prefix_credits import CreditBank

ENTRY = "script/read_quality_scale.py"
DESIGN = "be097184e2f24ea86c08e89895ee5691c6c61a83d015b93146e358e966d7c926"
CLASSES = {"uniform": UniformBank, "target": CreditBank, "greedy": CreditBank}


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    prev = (ROOT / read(src / "design.json")["source"]).resolve()
    assert read(src / "report.json")["complete"]
    rec = read(src / "replay.json")["records"]
    old = read(prev / "replay.json")["records"]
    fid = read(src / "fidelity.json")["records"]
    total = 0
    for i in range(2):
        out = root / f"qa-{i}"
        out.mkdir()
        cases = {}
        for a in CLASSES:
            (out / a).mkdir()
        for j in (i, i + 2):
            ref = src / f"qa-{j}"
            reader.clean.verify(ref)
            ref7 = prev / ref.name
            reader.clean.verify(ref7)
            base = read(ref7 / "queries.json")
            for k, qs in read(ref / "queries.json").items():
                assert k not in cases
                for a in CLASSES:
                    path = (ref7 if a == "uniform" else ref) / a / k
                    assert reader.sha(path) == (
                        old[k]["hashes"][a] if a == "uniform" else rec[k][a]["sha"]
                    )
                    (out / a / k).symlink_to(path.resolve())
                t = UniformBank.restore((out / "uniform" / k).read_bytes()).times()
                cases[k] = {}
                for u, q in qs.items():
                    times = q["selections"]["target"]
                    assert q["prompt"] == base[k][u]["prompt"]
                    assert (
                        times
                        == q["selections"]["greedy"]
                        == base[k][u]["selections"]["uniform"]
                    )
                    pos = fid[k]["rows"][u]["pos"]
                    assert [t[j] for j in pos] == times and len(times) == 16
                    cases[k][u] = {
                        "times": times,
                        "prompt": q["prompt"],
                        "rgb": {
                            a: [fid[k]["rgb_sha"][a][j] for j in pos] for a in CLASSES
                        },
                    }
        n = sum(map(len, cases.values()))
        total += n
        write(out / "queries.json", cases)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL),
                "questions": n,
                "design": DESIGN,
            },
        )
        freeze(out, design=DESIGN)
    assert total == 1096


def work(out):
    assert ROOT == out / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(out)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    p = read(out / "protocol.json")
    assert p["model"] == str(reader.MODEL) and p["design"] == DESIGN
    reader.GPU_COUNT = 1
    reader.PER_GPU = "69GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert all(len(x) == 1 for x in tokens) and len({t[0] for t in tokens}) == 4
    model.prefix = []
    model.letters = [x[0] for x in tokens]
    done = calls = 0
    for k, qs in read(out / "queries.json").items():
        banks = {
            a: cls.restore((out / a / k).read_bytes()) for a, cls in CLASSES.items()
        }
        stamps = banks["uniform"].times()
        assert all(b.times() == stamps for b in banks.values())
        pos = {t: i for i, t in enumerate(stamps)}
        for uid, q in qs.items():
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            times = q["times"]
            frames = [{"time": f"{t:.3f}"} for t in times]
            results = {}
            seen = {}
            for a, bank in banks.items():
                images = [bank.image(pos[t]) for t in times]
                hashes = tuple(
                    hashlib.sha256(im.tobytes()).hexdigest() for im in images
                )
                assert list(hashes) == q["rgb"][a] and all(
                    im.size == (336, 196) and im.mode == "RGB" for im in images
                )
                if hashes in seen:
                    other = seen[hashes]
                    results[a] = {**results[other], "reuse": other, "seconds": None}
                    continue
                start = time.monotonic()
                r = model.letters_of(final, frames, images)
                r.update(seconds=time.monotonic() - start, times=times)
                assert (
                    len(r["raw"]) == 4
                    and np.isfinite(r["raw"]).all()
                    and r["image_tokens"] == 1344
                )
                if not calls:
                    repeat = model.letters_of(final, frames, images)
                    delta = float(np.max(np.abs(np.subtract(repeat["raw"], r["raw"]))))
                    assert delta <= 0.05 and np.argmax(repeat["raw"]) == np.argmax(
                        r["raw"]
                    )
                    write(
                        folder / "gate.json",
                        {
                            "uid": uid,
                            "delta": delta,
                            "letters": model.letters,
                            "image_tokens": r["image_tokens"],
                        },
                    )
                calls += 1
                seen[hashes] = a
                results[a] = r
            write(folder / (uid + ".json"), results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": p["questions"],
                    "calls": calls,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert done == p["questions"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 79872
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
