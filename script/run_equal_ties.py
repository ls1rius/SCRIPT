"""Projection-based tie breaking only for the exactly tied BF16 choices."""

import argparse
import itertools
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_equal_bytes import collect, read, reader, write
from script_core.equal_bytes import load_small
from script_core.long_memory import load

ENTRY = "script/run_equal_ties.py"
DESIGN = "c9c69c8c159228745b8671e506a4cad829bbc728394edefae3f22b8fc796c702"
ARMS = ("compact", "original_pixels", "k64", "k192")


def tied(raw):
    if len(raw) != 4 or not np.isfinite(raw).all():
        raise ValueError("scores")
    return [i for i, v in enumerate(raw) if v == max(raw)]


def choose(raw, projection):
    if len(projection) != 4 or not np.isfinite(projection).all():
        raise ValueError("bad projection")
    return max(tied(raw), key=lambda i: projection[i])


def assemble(root):
    rows, _ = collect(root)
    assert rows == read(root / "report.json")["rows"]
    cases = {}
    allrows = {}
    paths = {}
    for i in range(3):
        src = root / f"part-{i}"
        gold = read(src / "evaluation.json")
        ar = read(src / "archived.json")
        for key, qs in read(src / "queries.json").items():
            for uid, q in qs.items():
                scores = read(src / "shards/s0" / (uid + ".json"))
                scores.update(ar[uid])
                targets = {arm: tied(scores[arm]["raw"]) for arm in ARMS}
                allrows[uid] = {
                    "key": key,
                    "answer": gold[uid]["answer"],
                    "targets": targets,
                }
                for arm, idx in targets.items():
                    if len(idx) < 2:
                        continue
                    cases.setdefault(key, []).append(
                        {
                            "uid": uid,
                            "arm": arm,
                            "prompt": q["prompt"],
                            "times": scores[arm]["times"],
                            "raw": scores[arm]["raw"],
                        }
                    )
                    paths[key] = src / "data"
    assert len(allrows) == 1274 and sum(map(len, cases.values())) == 381
    return cases, allrows, paths


def enumerate_rules(rows):
    totals = {}
    for p in itertools.permutations(range(4)):
        totals["".join("ABCD"[i] for i in p)] = {
            a: sum(
                "ABCD"[next(i for i in p if i in r["targets"][a])] == r["answer"]
                for r in rows.values()
            )
            for a in ARMS
        }
    assert list(totals["ABCD"].values()) == [515, 515, 508, 535]
    return totals


def prepare(out, src):
    cases, rows, paths = assemble(src)
    assert reader.sha(out.parent / "design.json") == DESIGN
    out.mkdir()
    (out / "data").mkdir()
    for key, folder in paths.items():
        for name in [key + ".original", key + ".small"]:
            (out / "data" / name).symlink_to(folder / name)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "questions": 381,
            "model": str(reader.MODEL_7B),
        },
    )
    write(out / "cases.json", cases)
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for d in ("script", "script_core"):
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = [p for p in out.rglob("*") if p.is_file()]
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )
    write(out.parent / "rules.json", enumerate_rules(rows))


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    reader.MODEL = reader.MODEL_7B
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    model.prefix = []
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert tokens == [[32], [33], [34], [35]]
    model.letters = [t[0] for t in tokens]
    torch = model.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    taps = []
    head = model.model.get_output_embeddings()
    assert head.bias is None and head.weight.dtype == torch.bfloat16

    def capture(layer, inputs, output):
        assert output.dtype == torch.bfloat16
        z = inputs[0][0, -1].float()
        w = layer.weight[model.letters].float()
        new = w @ z
        original = output[0, -1, model.letters]
        taps.append(
            {
                "original": original.float().tolist(),
                "projected": new.tolist(),
                "roundtrip": new.bfloat16().float().tolist(),
            }
        )

    hook = head.register_forward_hook(capture)
    done = 0
    for key, records in read(out / "cases.json").items():
        _, times, high = load(out / "data" / (key + ".original"), True)
        _, ts, low = load_small(out / "data" / (key + ".small"))
        assert ts == times
        for rec in records:
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [rec["prompt"]],
            }
            images = low if rec["arm"] == "compact" else high
            selected = rec["times"]
            r = model.letters_of(
                final,
                [{"time": f"{t:.3f}"} for t in selected],
                [images[times.index(t)] for t in selected],
            )
            assert len(taps) == 1 and r["image_tokens"] == 1344
            y = taps.pop()
            assert tied(y["original"]) == tied(rec["raw"]) == tied(r["raw"])
            y.update(
                raw=r["raw"],
                delta=float(np.max(np.abs(np.subtract(r["raw"], rec["raw"])))),
            )
            assert y["delta"] <= 0.05
            write(folder / (rec["uid"] + "." + rec["arm"] + ".json"), y)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": 381,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    hook.remove()
    assert done == 381


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        from script.report_equal_ties import report

        report(root)
