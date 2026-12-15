"""Disentangle added slots from image fidelity using an identical reader."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_double_grid import (
    DESIGN,
    DoubleGrid,
    Key8,
    freeze,
    read,
    reader,
    spread,
    write,
)
from script_core.capacity_curve import top16
from script_core.clock_query import target

ENTRY = "script/read_double_grid.py"
ARMS = ("low192", "low384")


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    old = {}
    for part in sorted(src.glob("part-*")):
        reader.clean.verify(part)
        for k, qs in read(part / "queries.json").items():
            assert k not in old
            old[k] = (part, qs)
    records = {}
    total = 0
    for g in sorted(root.glob("gpu-*")):
        reader.clean.verify(g)
        assert read(g / "control/queue_status.json")["state"] == "complete"
        folder = g / "shards/s0"
        for k, stems in read(g / "queries.json").items():
            part, original = old[k]
            path = folder / (k + ".bin")
            build = read(folder / (k + ".build.json"))
            assert reader.sha(path) == build["sha"]
            bank = DoubleGrid.restore(path.read_bytes())
            base = Key8.restore((part / "banks" / k).read_bytes())
            z = read(folder / (k + ".json"))
            assert z["times"] == bank.times()
            assert [int(t) for t in z["times"]] == spread(bank.n, 384)
            assert base.n == bank.n == build["n"]
            sub = build["sub"]
            assert base.times() == [z["times"][j] for j in sub]
            assert np.array_equal(base.matrix(), bank.matrix()[sub])
            assert z["uids"] == list(original) == list(stems)
            assert np.isfinite(z["scores"]).all() and z["max_diff"] < 1e-5
            qs = {}
            for i, (uid, q) in enumerate(original.items()):
                assert q["query"] == stems[uid]
                if target(stems[uid]) is not None:
                    continue
                low = top16(z["times"], z["scores"][i], sub)
                high = top16(z["times"], z["scores"][i], range(384))
                assert low == q["selections"]["key8"]
                qs[uid] = {
                    "prompt": q["prompt"],
                    "selections": {"low192": low, "low384": high},
                }
            assert k not in records
            records[k] = (path, part, qs)
            total += len(qs)
    assert len(records) == 83 and total == 1096
    return records


def prepare(root):
    records = inputs(root)
    groups = [{} for _ in range(4)]
    for k, (_, _, qs) in sorted(records.items(), key=lambda t: -len(t[1][2])):
        if qs:
            min(groups, key=lambda g: sum(map(len, g.values())))[k] = qs
    for i, queries in enumerate(groups):
        out = root / f"qa-{i}"
        out.mkdir()
        (out / "banks").mkdir()
        for k in queries:
            (out / "banks" / k).symlink_to(records[k][0])
        k = next(iter(queries))
        old = records[k][1]
        uid = next(iter(queries[k]))
        check = read(old / "shards/s0" / (uid + ".json"))["key8"]
        assert check["times"] == queries[k][uid]["selections"]["low192"]
        (out / "gate.bin").symlink_to((old / "banks" / k).resolve())
        write(
            out / "gate.json",
            {"key": k, "uid": uid, "times": check["times"], "raw": check["raw"]},
        )
        write(out / "queries.json", queries)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "questions": sum(map(len, queries.values())),
                "design": DESIGN,
                "model": str(reader.MODEL_7B),
            },
        )
        freeze(out, design=DESIGN)


def work(out, bank_class=DoubleGrid, arms=ARMS, *, alternatives=None):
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
        if alternatives is None:
            bank = bank_class.restore((out / "banks" / key).read_bytes())
            banks = {arm: bank for arm in arms}
        else:
            banks = {
                arm: alternatives[arm].restore((out / arm / key).read_bytes())
                for arm in arms
            }
        stamps = banks[arms[0]].times()
        assert all(b.times() == stamps for b in banks.values())
        pos = {t: i for i, t in enumerate(stamps)}
        for uid, q in qs.items():
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            if not done:
                gate = read(out / "gate.json")
                assert gate["uid"] == uid and gate["key"] == key
                high = Key8.restore((out / "gate.bin").read_bytes())
                index = {t: j for j, t in enumerate(high.times())}
                times = gate["times"]
                raw = model.letters_of(
                    final,
                    [{"time": f"{t:.3f}"} for t in times],
                    [high.image(index[t]) for t in times],
                )["raw"]
                delta = float(np.max(abs(np.subtract(raw, gate["raw"]))))
                assert delta <= 0.05 and np.argmax(raw) == np.argmax(gate["raw"])
                write(folder / "gate.json", {"delta": delta, "uid": uid})
                del high
            results = {}
            for arm in arms:
                times = q["selections"][arm]
                if reuse := q.get("same_pixels", {}).get(arm):
                    results[arm] = {"reuse_pixels": reuse, "times": times}
                    continue
                if (
                    results
                    and banks[arm] is banks[arms[0]]
                    and times == results[arms[0]]["times"]
                ):
                    results[arm] = dict(
                        results[arms[0]], seconds=None, reuse="same_input"
                    )
                    continue
                rgb = [banks[arm].image(pos[t]) for t in times]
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
