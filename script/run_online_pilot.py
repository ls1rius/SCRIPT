"""7B TwinPast pilot. Run freeze, supervise --gpu 02, then report on prepared replay."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as reader
from script_core import reader_calibration as rc
from script_core.q4_reader_replay import atomic_write as write

ENTRY = "script/run_online_pilot.py"
LEASE = 21504
ARMS = [
    "spread16",
    "uniform16",
    "recent16",
    "change16",
    "random16",
    "spread32",
    "oracle16",
    "swap16",
]
read = reader.read


def freeze(out, *, arms=ARMS, protocol=None, selection_file="pilot.json"):
    if (out / "frozen_hashes.json").exists() or (out / "control").exists():
        raise ValueError("Use a new experiment root")
    files = [p for d in ["script", "script_core"] for p in (ROOT / d).rglob("*.py")]
    for src in files:
        dest = out / "runtime" / src.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    cases = read(out / "cases.json")
    ids = read(out / selection_file)
    assert (
        len(set(ids)) == (60 if protocol is None else len(ids))
        and ids
        and set(cases) == {i + "_" + b for i in ids for b in "AB"}
    )
    assert all(
        set(x["arms"]) == set(arms) and len(x["options"]) in (2, 4, 6)
        for x in cases.values()
    )
    write(
        out / "protocol.json",
        protocol
        if protocol is not None
        else {
            "at": reader.now(),
            "arms": ARMS,
            "primary": "PairAcc oracle16 vs spread16 and swap16",
            "pilot_only": True,
            "diagnostic": "oracle16 and swap16 use annotated intervals; uniform16 knows prefix duration",
            "version": "twinpast-7b-online-v1",
            "model": str(reader.MODEL_7B),
            "lease_mib": LEASE,
        },
    )
    paths = [
        out / p
        for p in [
            "cases.json",
            "coverage.json",
            selection_file,
            "meta/data.jsonl",
            "protocol.json",
        ]
    ]
    paths += list((out / "runtime").rglob("*.py")) + [
        out / "frames" / f"{i}.npy" for i in cases
    ]
    write(
        out / "frozen_hashes.json",
        {str(p.relative_to(out)): reader.sha(p) for p in paths},
    )


def work(out, arms=ARMS, *, large=False):
    import numpy as np
    from PIL import Image

    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("Use the supervisor")
    folder = out / "shards/s0"
    folder.mkdir(parents=True, exist_ok=False)
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    if large:
        from script import run_caption_32b as adaptive

        leases = [int(v) for v in os.environ["VIDEOAGENT_LEASES_MIB"].split(",")]
        limits = {
            i: f"{(m - adaptive.WEIGHT_MARGIN_MIB) // 1024}GiB"
            for i, m in enumerate(leases)
        }
        model = reader.Reader32(limits, device_map="sequential")
        write(
            folder / "placement.json",
            {
                "leases": leases,
                "limits": limits,
                "map": {k: str(v) for k, v in model.model.hf_device_map.items()},
            },
        )
    else:
        reader.MODEL = reader.MODEL_7B
        reader.GPU_COUNT = 1
        reader.PER_GPU = "18GiB"
        model = reader.Reader32()
    rc.LETTERS = "ABCDEF"
    prefix, letters = rc.letter_token_ids(
        lambda s: model.processor.tokenizer.encode(s, add_special_tokens=False)
    )
    assert (
        prefix == model.prefix
        and letters[:5] == model.letters
        and len(set(letters)) == 6
    )
    cases = read(out / "cases.json")
    reuse = None
    if (out / "resume.json").exists():
        from script.resume_memory import Prefix

        reuse = Prefix(out)
    for j, (uid, case) in enumerate(cases.items()):
        if reuse and reuse.restore(uid):
            continue
        array = np.load(
            out / "frames" / f"{uid}.npy", mmap_mode="r", allow_pickle=False
        )
        model.letters = letters[: len(case["options"])]
        prompt = (
            case["question"]
            + "\n"
            + "\n".join(f"{l}. {o}" for l, o in zip(rc.LETTERS, case["options"]))
        )
        final = {
            "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
            "prompts": [prompt],
        }
        cache = {}
        outputs = {}
        for arm in arms:
            archived = case.get("archived", {}).get(arm)
            if archived is not None and j:
                outputs[arm] = dict(archived, seconds=None)
                continue
            idx = tuple(case["arms"][arm])
            sizes = tuple(case.get("sizes", {}).get(arm, [84] * len(idx)))
            assert len(sizes) == len(idx) and set(sizes) <= {28, 84}
            clock = tuple(case.get("clock", {}).get(arm, idx))
            assert len(clock) == len(idx) and sorted(set(clock)) == list(clock)
            untimed = arm in case.get("untimed", [])
            key = (idx, sizes, clock, untimed)
            if key in cache:
                outputs[arm] = dict(cache[key], seconds=None)
                continue
            frames = [{"time": f"{case['times'][i]:.3f}"} for i in clock]
            images = [Image.fromarray(array[i]) for i in idx]
            if 28 in sizes:
                from script_core.memory_resolution import shrink

                images = [
                    shrink(im) if tok == 28 else im for im, tok in zip(images, sizes)
                ]
            start = time.monotonic()
            message = dict(final, untimed_frames=True) if untimed else final
            scores = model.letters_of(message, frames, images)
            if (
                archived is not None
                and max(abs(a - b) for a, b in zip(scores["raw"], archived["raw"]))
                > 0.05
            ):
                raise ValueError("archived score mismatch")
            scores["seconds"] = time.monotonic() - start
            assert (
                scores["image_tokens"] == sum(sizes)
                and np.isfinite(scores["raw"]).all()
            )
            if not j and not cache:
                check = model.letters_of(message, frames, images)
                assert (
                    max(abs(a - b) for a, b in zip(check["raw"], scores["raw"])) < 0.05
                )
            outputs[arm] = cache[key] = scores
        write(folder / f"{uid}.json", outputs)
        write(
            folder / "progress.json",
            {
                "at": reader.now(),
                "completed": j + 1,
                "planned": len(cases),
                "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
            },
        )
        print(j + 1, uid, flush=True)


def report(out):
    from statistics import mean

    from scipy.stats import binomtest

    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (out / "meta/data.jsonl").read_text().splitlines())
    }
    ids = read(out / "pilot.json")
    pred = {k: {} for k in ARMS}
    entries = {k: [] for k in ARMS}
    for i in ids:
        for b in "AB":
            row = read(out / "shards/s0" / f"{i}_{b}.json")
            for arm in ARMS:
                entries[arm].append(row[arm])
                pred[arm][i, b] = "ABCDEF"[rc.argmax(row[arm]["raw"])]
    hit = {
        k: {
            i
            for i in ids
            if all(p[i, b] == labels[i]["answer_" + b.lower()] for b in "AB")
        }
        for k, p in pred.items()
    }
    metrics = {}
    for k, p in pred.items():
        times = [e["seconds"] for e in entries[k] if e["seconds"] is not None]
        metrics[k] = {
            "pairs": len(hit[k]),
            "branches": sum(
                v == labels[i]["answer_" + b.lower()] for (i, b), v in p.items()
            ),
            "same": sum(p[i, "A"] == p[i, "B"] for i in ids),
            "tokens": mean(e["tokens"] for e in entries[k]),
            "mean_forward_s": mean(times) if times else None,
            "uncached": len(times),
        }
    comps = []
    for k, ref in [
        ("oracle16", "spread16"),
        ("oracle16", "swap16"),
        ("change16", "spread16"),
        ("spread32", "spread16"),
    ]:
        gains = len(hit[k] - hit[ref])
        losses = len(hit[ref] - hit[k])
        comps.append(
            {
                "method": k,
                "reference": ref,
                "gains": gains,
                "losses": losses,
                "p": binomtest(gains, gains + losses).pvalue if gains + losses else 1.0,
            }
        )
    result = {
        "at": reader.now(),
        "pairs": len(ids),
        "metrics": metrics,
        "comparisons": comps,
    }
    write(out / "report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["freeze", "supervise", "work", "report"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=["02"])
    args = parser.parse_args()
    out = args.out.resolve()
    if args.cmd == "supervise":
        if args.gpu != "02":
            parser.error("Specify --gpu 02")
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(out, list(args.gpu))
    else:
        {"freeze": freeze, "work": work, "report": report}[args.cmd](out)
