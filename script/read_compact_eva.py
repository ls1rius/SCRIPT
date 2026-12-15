"""Use identical compact JPEGs, time labels and prompts for a retrieval 2x2."""

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_compact_eva import (
    DESIGN,
    choices,
    dispatch,
    freeze,
    load_small,
    read,
    reader,
    source,
    write,
)

ENTRY = "script/read_compact_eva.py"
LEASE = 21504
ARMS = ("clip", "eva", "rot_clip", "rot_eva")
EFFECTS = {
    "direct": {"eva": 1, "clip": -1},
    "interaction": {"eva": 1, "rot_eva": -1, "clip": -1, "rot_clip": 1},
    "clip_pair": {"clip": 1, "rot_clip": -1},
    "eva_pair": {"eva": 1, "rot_eva": -1},
    "donors": {"rot_eva": 1, "rot_clip": -1},
}


def build(root):
    src = source(root)
    d = root / "encoder"
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    stems = read(d / "queries.json")
    folder = d / "shards/s0"
    assert read(folder / "progress.json")["completed"] == 166
    parts = []
    ledger = {}
    for i in range(3):
        p = src / f"part-{i}"
        reader.clean.verify(p)
        qs = read(p / "queries.json")
        tasks = {}
        for k, group in qs.items():
            assert stems[k] == {u: q["query"] for u, q in group.items()}
            assert (d / "banks" / k).resolve() == (
                p / "data" / (k + ".small")
            ).resolve()
            _, ts, _ = load_small(d / "banks" / k)
            ref = read(p / "shards/s0" / (k + ".retrieval.json"))
            files = [folder / (k + "." + m + ".json") for m in ("clip", "eva")]
            clip, eva = map(read, files)
            assert all(
                z["uids"] == list(group) and ts == z["times"] for z in (clip, eva, ref)
            )
            delta = float(np.max(abs(np.subtract(clip["scores"], ref["scores"]))))
            assert delta < 1e-5
            arms = choices(k, group, ts, ref["scores"], eva["scores"])
            assert arms == choices(k, group, ts, clip["scores"], eva["scores"])
            ledger[k] = {"delta": delta, "sha": [reader.sha(f) for f in files]}
            tasks[k] = {}
            for uid, q in group.items():
                old = read(p / "shards/s0" / (uid + ".json"))["compact"]
                assert old["times"] == arms[uid]["clip"] and old["image_tokens"] == 1344
                tasks[k][uid] = {"views": arms[uid], "prompt": q["prompt"]}
        parts.append((tasks, p))
    assert len(ledger) == len(stems) == 83
    return parts, ledger


def prepare(root):
    parts, ledger = build(root)
    write(root / "ledger.json", ledger)
    for i, (tasks, p) in enumerate(parts):
        d = root / f"qa-{i}"
        (d / "banks").mkdir(parents=True)
        for k in tasks:
            (d / "banks" / k).symlink_to((p / "data" / (k + ".small")).resolve())
        u = next(iter(next(iter(tasks.values()))))
        ref = read(p / "shards/s0" / (u + ".json"))["compact"]
        write(d / "reference.json", {"uid": u, "raw": ref["raw"]})
        write(d / "queries.json", tasks)
        write(
            d / "protocol.json",
            {
                "model": str(reader.MODEL_7B),
                "lease": LEASE,
                "questions": sum(map(len, tasks.values())),
                "at": reader.now(),
            },
        )
        freeze(d, design=DESIGN)


def work(d):
    assert ROOT == d / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(d)
    folder = d / "shards/s0"
    folder.mkdir(parents=True)
    reader.MODEL = reader.MODEL_7B
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    plan = read(d / "protocol.json")
    assert plan["model"] == str(reader.MODEL)
    model = reader.Reader32()
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert tokens == [[32], [33], [34], [35]]
    model.letters = [a[0] for a in tokens]
    model.prefix = []
    done = 0
    ref = read(d / "reference.json")
    for k, group in read(d / "queries.json").items():
        _, ts, images = load_small(d / "banks" / k)
        for u, q in group.items():
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            results = {}
            for m in ARMS if not done else ARMS[1:]:
                seq = q["views"][m]
                frames = [{"time": f"{t:.3f}"} for t in seq]
                rgb = [images[ts.index(t)] for t in seq]
                start = time.monotonic()
                z = model.letters_of(final, frames, rgb)
                z.update(times=seq, seconds=time.monotonic() - start)
                assert (
                    z["image_tokens"] == 1344
                    and len(z["raw"]) == 4
                    and np.isfinite(z["raw"]).all()
                )
                if m == "clip":
                    delta = float(np.max(abs(np.subtract(z["raw"], ref["raw"]))))
                    assert (
                        u == ref["uid"]
                        and delta <= 0.05
                        and np.argmax(z["raw"]) == np.argmax(ref["raw"])
                    )
                    write(folder / "gate.json", {"uid": u, "delta": delta})
                results[m] = z
            write(folder / (u + ".json"), results)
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
    dispatch(ENTRY, prepare, work, LEASE)
