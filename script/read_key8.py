"""Read 16 frames from fixed 192-slot key-bearing visual memory."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import DESIGN, Key8, freeze, read, reader, top16, write
from script_core.long_memory import load

ENTRY = "script/read_key8.py"
ARMS = ("key8", "rescan4693")


def build(src, old):
    folder = src / "shards/s0"
    builds = read(folder / "builds.json")
    stems = read(src / "queries.json")
    queries = read(old / "queries.json")
    checks = {}
    for key, qs in queries.items():
        path = folder / (key + ".key8")
        assert reader.sha(path) == builds[key]["sha"]
        bank = Key8.restore(path.read_bytes())
        result = read(folder / (key + ".json"))
        times = bank.times()
        assert result["times"] == times and result["uids"] == list(qs) == list(
            stems[key]
        )
        for i, (uid, q) in enumerate(qs.items()):
            assert q["query"] == stems[key][uid]
            q["selections"] = {}
            for arm in ARMS:
                v = result[arm][i]
                assert np.isfinite(v).all()
                q["selections"][arm] = top16(times, v, range(192))
            if not checks:
                raw = read(old / "archived.json")[uid]["k192"]
                checks = {
                    "uid": uid,
                    "key": key,
                    "times": raw["times"],
                    "raw": raw["raw"],
                }
    return queries, checks


def prepare(root):
    src = root / "gpu"
    reader.clean.verify(src)
    assert (
        read(src / "report.json")["complete"]
        and reader.sha(src / "design.json") == DESIGN
    )
    source = Path(read(src / "protocol.json")["source"])
    assert read(source / "report.json")["complete"]
    for j in range(3):
        old = source / f"part-{j}"
        reader.clean.verify(old)
        out = root / f"part-{j}"
        queries, checks = build(src, old)
        out.mkdir()
        (out / "banks").mkdir()
        for key in queries:
            (out / "banks" / key).symlink_to(src / "shards/s0" / (key + ".key8"))
        (out / "gate.bin").symlink_to(old / "data" / (checks["key"] + ".original"))
        write(out / "queries.json", queries)
        write(out / "gate.json", checks)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "source": str(src),
                "old": str(old),
                "questions": sum(map(len, queries.values())),
                "design": DESIGN,
            },
        )
        freeze(out)
        print(j, len(queries), flush=True)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    plan = read(out / "protocol.json")
    reader.MODEL = Path(plan["model"])
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == 4
    model.letters = [t[0] for t in tokens]
    model.prefix = []
    done = 0
    for key, qs in read(out / "queries.json").items():
        bank = Key8.restore((out / "banks" / key).read_bytes())
        pos = {t: i for i, t in enumerate(bank.times())}
        for uid, q in qs.items():
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            if not done:
                gate = read(out / "gate.json")
                assert gate["uid"] == uid and gate["key"] == key
                _, stamps, high = load(out / "gate.bin", True)
                assert stamps == list(pos)
                times = gate["times"]
                raw = model.letters_of(
                    final,
                    [{"time": f"{t:.3f}"} for t in times],
                    [high[pos[t]] for t in times],
                )["raw"]
                delta = float(np.max(abs(np.subtract(raw, gate["raw"]))))
                assert delta <= 0.05 and np.argmax(raw) == np.argmax(gate["raw"])
                write(folder / "gate.json", {"delta": delta, "uid": uid})
                del high
            results = {}
            for arm in ARMS:
                times = q["selections"][arm]
                if results and times == results[ARMS[0]]["times"]:
                    results[arm] = dict(
                        results[ARMS[0]], seconds=None, reuse="same_input"
                    )
                    continue
                rgb = [bank.image(pos[t]) for t in times]
                frames = [{"time": f"{t:.3f}"} for t in times]
                start = time.monotonic()
                r = model.letters_of(final, frames, rgb)
                r.update(times=times, seconds=time.monotonic() - start)
                assert (
                    len(r["raw"]) == 4
                    and np.isfinite(r["raw"]).all()
                    and r["image_tokens"] == 1344
                )
                results[arm] = r
            write(folder / f"{uid}.json", results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": plan["questions"],
                    "completed": done,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert done == plan["questions"]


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
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
