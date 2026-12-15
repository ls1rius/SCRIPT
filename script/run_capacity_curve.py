"""Replay the write budget with fixed-size readout. One worker per disjoint video batch."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.audit_long_memory import bank
from script.run_online_pilot import read, reader, write
from script_core.capacity_curve import select, subgrids
from script_core.long_memory import load
from script_core.nested_memory import load_nested

ENTRY = "script/run_capacity_curve.py"
DESIGN_SHA = "9671a49b5aeaf336060b34d1a27ba781261bccb26133ae9111002c94adfacfee"
LETTERS = "ABCD"
REUSE = {"k16": "compressed", "k192": "top", "text": "text"}


def prepare(series, study, out, batches, development=None):
    if out.exists() or reader.sha(study / "design.json") != DESIGN_SHA:
        raise ValueError(out)
    if development:
        if (
            batches != ["batch-001", "batch-002"]
            or not read(development / "report.json")["complete"]
        ):
            raise ValueError("development mismatch")
        dev = read(development / "queries.json")
    else:
        if not batches or any(int(x.removeprefix("batch-")) < 5 for x in batches):
            raise ValueError("reserved batches")
    data = {}
    gold = {}
    sources = {}
    archive = {}
    gate = None
    frozen = {}
    for batch in batches:
        src = series / "qa" / batch
        if not read(src / "report.json")["complete"]:
            raise ValueError("partial baseline")
        hashes = read(src / "frozen_hashes.json")
        for rel in ["protocol.json", "queries.json", "evaluation.json"]:
            if reader.sha(src / rel) != hashes[rel]:
                raise ValueError(rel)
        plan = read(src / "protocol.json")
        assert plan["model"] == str(reader.MODEL_7B)
        labels = read(src / "evaluation.json")
        for key, qs in read(src / "queries.json").items():
            assert key not in data
            folder = src / "shards/s0"
            state = series / "states" / key
            nested = key in plan.get("nested_keys", [])
            for name in ["metadata.json", "compressed.bin"] + (
                ["nested.mem"] if nested else []
            ):
                rel = "states/" + key + "/" + name
                if reader.sha(series / rel) != hashes[rel]:
                    raise ValueError(rel)
                frozen[rel] = hashes[rel]
            meta = read(state / "metadata.json")
            times = bank(state / "compressed.bin")
            sim = read(folder / f"{key}.retrieval.json")
            extra = read(folder / f"{key}.nested.retrieval.json") if nested else None
            assert sim["uids"] == list(qs)
            if nested:
                n, more, _ = load_nested(state / "nested.mem", decode=False)
                assert n == meta["samples"] and more == extra["times"]
            choices, rotation = select(key, meta["samples"], times, sim, extra)
            data[key] = {}
            grids = {
                a: [times[j] for j in idx]
                for a, idx in subgrids(meta["samples"]).items()
            }
            if nested:
                grids["nested_top"] = more
            sources[key] = {
                "batch": batch,
                "rotation": rotation,
                "grids": grids,
                "score_sha": reader.sha(folder / f"{key}.retrieval.json"),
                "nested_score_sha": reader.sha(folder / f"{key}.nested.retrieval.json")
                if nested
                else None,
            }
            for uid, q in qs.items():
                assert uid not in gold and labels[uid]["video"] == key
                base = read(folder / f"{uid}.json")
                assert choices[uid]["k16"] == base["compressed"]["times"]
                assert choices[uid]["k192"] == base["top"]["times"]
                if gate is None:
                    gate = {"uid": uid, "prefix_scores": base["compressed"]["raw"]}
                if development:
                    prev = read(development / "shards/s0" / f"{uid}.json")
                    assert dev[key][uid]["prompt"] == q["prompt"]
                    archive[uid] = {}
                    for arm, original in REUSE.items():
                        assert prev[original]["times"] == choices[uid][arm]
                        archive[uid][arm] = prev[original]
                data[key][uid] = {"prompt": q["prompt"], "selections": choices[uid]}
                gold[uid] = labels[uid]
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    spec = {
        "at": reader.now(),
        "model": str(reader.MODEL_7B),
        "batches": batches,
        "design_sha": DESIGN_SHA,
        "source": str(series),
        "reuse": str(development) if development else None,
        "questions": len(gold),
        "videos": list(data),
    }
    for name, x in [
        ("protocol", spec),
        ("cases", data),
        ("evaluation", gold),
        ("sources", sources),
        ("gate", gate),
        ("archived", archive),
    ]:
        dest = out / (name + ".json")
        write(dest, x)
        frozen[dest.name] = reader.sha(dest)
    shutil.copyfile(study / "design.json", out / "design.json")
    frozen["design.json"] = DESIGN_SHA
    for directory in ("script", "script_core"):
        for path in (ROOT / directory).rglob("*.py"):
            dest = out / "runtime" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            frozen[str(dest.relative_to(out))] = reader.sha(dest)
    write(out / "frozen_hashes.json", frozen)


def work(out, display_clock=None, *, multires=False, order_mode=False):
    if order_mode and (multires or display_clock is not None):
        raise ValueError("untimed order controls require fixed-size images")
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    folder = out / "shards/s0"
    folder.mkdir(parents=True, exist_ok=False)
    reader.MODEL = reader.MODEL_7B
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    model.letters = model.letters[:4]
    tok = model.processor.tokenizer
    tokens = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == 4
    archive = read(out / "archived.json")
    gate = read(out / "gate.json")
    planned = read(out / "protocol.json")["questions"]
    done = 0
    for key, qs in read(out / "cases.json").items():
        state = out / "states" / key
        _, times, images = load(state / "compressed.bin", True)
        pixels = dict(zip(times, images))
        if "nested_top" in next(iter(qs.values()))["selections"]:
            _, stamp, extra = load_nested(state / "nested.mem")
            for t, im in zip(stamp, extra):
                if t in pixels:
                    assert pixels[t].tobytes() == im.tobytes()
                else:
                    pixels[t] = im
        for uid, q in qs.items():
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
            }
            results = {}
            cache = {}
            for arm, chosen in q["selections"].items():
                sizes = q["sizes"][arm] if multires else [84] * len(chosen)
                if len(sizes) != len(chosen) or not set(sizes) <= {28, 84}:
                    raise ValueError("invalid visual token counts")
                if (
                    sum(sizes) != (0 if arm == "text" else 1344)
                    or sorted(set(chosen)) != chosen
                ):
                    raise ValueError(arm)
                clock = chosen if display_clock is None else display_clock(q, arm)
                if len(clock) != len(chosen) or sorted(set(clock)) != clock:
                    raise ValueError("invalid displayed timestamps")
                untimed = order_mode and arm != "high16"
                shown = chosen
                if untimed:
                    shown = q["presentation"][arm]
                    if sorted(shown) != chosen:
                        raise ValueError("presentation must preserve the selected set")
                message = dict(final, untimed_frames=True) if untimed else final
                signature = tuple(shown), tuple(clock), tuple(sizes), untimed
                initial = not done and not results
                if signature in cache:
                    results[arm] = dict(
                        cache[signature], seconds=None, reuse="same_input"
                    )
                    continue
                saved = archive.get(uid, {}).get(arm)
                if saved and (
                    saved["times"] != chosen
                    or clock != chosen
                    or 28 in sizes
                    or untimed
                ):
                    raise ValueError("cannot reuse a different input")
                if saved and not initial:
                    results[arm] = cache[signature] = dict(
                        saved, seconds=None, reuse="development"
                    )
                    continue
                rgb = [pixels[t] for t in shown]
                if 28 in sizes:
                    from script_core.memory_resolution import shrink

                    rgb = [shrink(im) if k == 28 else im for im, k in zip(rgb, sizes)]
                frames = [{"time": f"{t:.3f}"} for t in clock]
                if initial:
                    assert (
                        arm == ("high16" if multires or order_mode else "k16")
                        and uid == gate["uid"]
                    )
                    prefix = model.letters_of(final, frames, rgb)
                    delta = float(
                        np.max(abs(np.subtract(prefix["raw"], gate["prefix_scores"])))
                    )
                    assert delta <= 0.05
                    model.prefix = []
                    model.letters = [t[0] for t in tokens]
                start = time.monotonic()
                r = model.letters_of(message, frames, rgb)
                r.update(seconds=time.monotonic() - start, times=chosen)
                if untimed:
                    r.update(untimed=True, presentation=shown)
                if clock != chosen:
                    r["displayed_times"] = clock
                assert (
                    len(r["raw"]) == 4
                    and np.isfinite(r["raw"]).all()
                    and r["image_tokens"] == sum(sizes)
                )
                if initial:
                    check = saved or model.letters_of(final, frames, rgb)
                    diff = float(np.max(abs(np.subtract(check["raw"], r["raw"]))))
                    if diff > 0.05:
                        raise ValueError("readout drift")
                    write(
                        folder / "gate.json",
                        {
                            "prefix_delta": delta,
                            "direct_delta": diff,
                            "source": "development" if saved else "repeat",
                        },
                    )
                results[arm] = cache[signature] = r
            write(folder / f"{uid}.json", results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": planned,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
            print(done, key, uid, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--series", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--development", type=Path)
    p.add_argument("--batches", nargs="+")
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(
            a.series.resolve(),
            a.study.resolve(),
            out,
            a.batches,
            a.development.resolve() if a.development else None,
        )
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    elif a.cmd == "work":
        work(out)
    else:
        from script.report_capacity_curve import report

        write(out / "report.json", report([out]))


if __name__ == "__main__":
    main()
