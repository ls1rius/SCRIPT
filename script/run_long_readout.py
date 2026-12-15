"""Paired prefix sensitivity of Qwen2.5-VL on previously selected LVBench frames."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.report_long_memory import compare
from script.run_online_pilot import read, reader, write
from script_core.long_memory import load

ENTRY = "script/run_long_readout.py"
ARMS = ["raw16", "compressed", "top", "strat", "text", "ref16"]
LETTERS = "ABCD"


def prepare(series, batches, out):
    if out.exists():
        raise ValueError(out)
    queries = {}
    gold = {}
    for name in batches:
        base = series / "qa" / name
        if not read(base / "report.json")["complete"]:
            raise ValueError(name)
        p = read(base / "protocol.json")
        assert p["model"] == str(reader.MODEL_7B) and set(ARMS) <= set(p["arms"])
        frozen = read(base / "frozen_hashes.json")
        for rel in ["protocol.json", "queries.json", "evaluation.json"]:
            if reader.sha(base / rel) != frozen[rel]:
                raise ValueError(rel)
        labels = read(base / "evaluation.json")
        for key, qs in read(base / "queries.json").items():
            if key in queries:
                raise ValueError("repeated video")
            for f in ["raw.bin", "compressed.bin"]:
                rel = f"states/{key}/{f}"
                if reader.sha(series / rel) != frozen[rel]:
                    raise ValueError(rel)
            queries[key] = {}
            for uid, q in qs.items():
                assert uid not in gold and labels[uid]["video"] == key
                row = read(base / "shards/s0" / f"{uid}.json")
                arms = [a for a in ARMS if a != "ref16" or labels[uid]["bounds"]]
                queries[key][uid] = {
                    "prompt": q["prompt"],
                    "clock": {a: row[a]["times"] for a in arms},
                }
                gold[uid] = {
                    "key": key,
                    "answer": labels[uid]["answer"],
                    "prior": {a: row[a]["raw"] for a in arms},
                }
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    plan = {
        "at": reader.now(),
        "version": "lv-direct-v1",
        "model": str(reader.MODEL_7B),
        "source": str(series),
        "batches": batches,
        "arms": ARMS,
        "n": len(gold),
        "primary": "Direct vs prediction-prefix on strat. Frozen pixels, prompts and exact clock values. Compare accuracy, marginal letter histogram and total mass assigned to the four letters. No free generation or leading space at assistant start.",
        "secondary": "Compare strat vs compressed and strat vs text under direct scoring. ref16 uses the interval, excluded if absent. Exploratory when selected after observing prefix bias.",
    }
    paths = []
    for f, v in [("protocol", plan), ("queries", queries), ("evaluation", gold)]:
        file = out / (f + ".json")
        write(file, v)
        paths.append(file)
    first = next(iter(gold))
    write(out / "gate.json", {"uid": first, "raw16": gold[first]["prior"]["raw16"]})
    paths.append(out / "gate.json")
    for key in queries:
        paths.extend(out / "states" / key / f for f in ("raw.bin", "compressed.bin"))
    for folder in ["script", "script_core"]:
        for src in (ROOT / folder).rglob("*.py"):
            dst = out / "runtime" / src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
            paths.append(dst)
    write(
        out / "frozen_hashes.json",
        {str(p.relative_to(out)): reader.sha(p) for p in paths},
    )


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    folder = out / "shards/s0"
    folder.mkdir(exist_ok=False, parents=True)
    reader.MODEL = reader.MODEL_7B
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    model.letters = model.letters[:4]
    tok = model.processor.tokenizer
    encoded = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    assert all(len(x) == 1 for x in encoded)
    tokens = [x[0] for x in encoded]
    assert len(set(tokens)) == 4
    gate = read(out / "gate.json")
    n = read(out / "protocol.json")["n"]
    done = 0
    for key, qs in read(out / "queries.json").items():
        banks = {}
        for name in ["raw", "compressed"]:
            _, clock, pixels = load(
                out / "states" / key / (name + ".bin"), name == "compressed"
            )
            banks[name] = dict(zip(clock, pixels))
        for uid, q in qs.items():
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            results = {}
            cache = {}
            for arm, times in q["clock"].items():
                kind = "raw" if arm == "raw16" else "compressed"
                ck = (kind, tuple(times))
                if ck in cache:
                    results[arm] = dict(cache[ck], seconds=None)
                    continue
                images = [banks[kind][t] for t in times]
                frames = [{"time": f"{t:.3f}"} for t in times]
                if not done and not cache:
                    assert arm == "raw16" and uid == gate["uid"]
                    old = model.letters_of(final, frames, images)["raw"]
                    delta = float(np.max(abs(np.subtract(old, gate["raw16"]))))
                    if delta > 0.05:
                        raise ValueError(("anchor", delta))
                    write(
                        folder / "gate.json",
                        {
                            "anchor_max_delta": delta,
                            "old": model.letters,
                            "direct": tokens,
                        },
                    )
                    model.prefix = []
                    model.letters = tokens
                start = time.monotonic()
                v = model.letters_of(final, frames, images)
                v.update(seconds=time.monotonic() - start, times=times)
                assert (
                    len(v["raw"]) == 4
                    and np.isfinite(v["raw"]).all()
                    and v["image_tokens"] == len(times) * 84
                )
                if not done and not cache:
                    repeat = model.letters_of(final, frames, images)
                    assert np.max(abs(np.subtract(v["raw"], repeat["raw"]))) < 0.05
                results[arm] = cache[ck] = v
            write(folder / f"{uid}.json", results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": n,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
            print(done, key, uid, flush=True)


def report(out):
    plan = read(out / "protocol.json")
    rows = []
    scores = {}
    for uid, gold in read(out / "evaluation.json").items():
        current = read(out / "shards/s0" / f"{uid}.json")
        assert set(current) == set(gold["prior"])
        ok = {}
        for arm, v in current.items():
            for mode, raw in [("direct", v["raw"]), ("prior", gold["prior"][arm])]:
                name = f"{mode}_{arm}"
                ok[name] = LETTERS[np.argmax(raw)] == gold["answer"]
                scores.setdefault(name, []).append(raw)
        rows.append({"key": gold["key"], "ok": ok})
    assert len(rows) == plan["n"]
    metrics = {}
    for name, raw in scores.items():
        hist = np.bincount(np.argmax(raw, axis=1), minlength=4)
        metrics[name] = {
            "n": len(raw),
            "correct": sum(r["ok"].get(name, False) for r in rows),
            "ABCD": hist.tolist(),
            "median_mass": float(np.median(np.exp(raw).sum(axis=1))),
        }
    comparisons = [compare("direct_" + a, "prior_" + a, rows) for a in ARMS] + [
        compare("direct_strat", "direct_" + a, rows) for a in ["compressed", "text"]
    ]
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "metrics": metrics,
            "comparisons": comparisons,
        },
    )
    print(metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    ap.add_argument("--series", type=Path)
    ap.add_argument("--batches", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", choices=["0123"])
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.series.resolve(), a.batches, out)
    elif a.cmd == "supervise":
        if not a.gpu:
            ap.error("pass --gpu")
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    elif a.cmd == "work":
        work(out)
    else:
        report(out)
