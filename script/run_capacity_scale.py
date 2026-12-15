"""Reproduce LVBench untimed storage, matching and ordering contrasts on 32B."""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.continue_lv_order_transfer import DESIGN as MATCHED
from script.continue_untimed_capacity import DESIGN as SMALL
from script.read_quality_scale import freeze, read, reader, write
from script.run_credit_ties import tied
from script_core.long_memory import load

DESIGN = "68f50fc1023b42ac259cbf8bdeb7b9db548a21191a386a7e02e2f5c4aaab6d64"
ENTRY = "script/run_capacity_scale.py"
ARMS = ("matched", "small", "rotated", "middle_rev")


def join(x, y):
    if x["prompt"] != y["prompt"]:
        raise ValueError("prompt mismatch")
    a = y["presentation"]["natural"]
    assert x["selections"]["high16"] == y["selections"]["high16"] == a
    b = y["presentation"]["middle_rev"]
    assert b == a[:1] + a[-2:0:-1] + a[-1:]
    views = {
        "matched": a,
        "small": x["presentation"]["small"],
        "rotated": x["presentation"]["rotated"],
        "middle_rev": b,
    }
    for k in ARMS[:3]:
        assert len(views[k]) == 16 and sorted(set(views[k])) == views[k]
        if k != "matched":
            assert x["selections"][k] == views[k]
    return {"prompt": x["prompt"], "views": views}


def collect(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    s, m = [ROOT / plan[k] for k in ("small", "matched")]
    assert all(read(p / "report.json")["complete"] for p in (s, m))
    data = {}
    sources = {}
    for part in sorted((s / "test").glob("batch-*")):
        ref = m / "test" / part.name
        for p, h in [(part, SMALL), (ref, MATCHED)]:
            reader.clean.verify(p)
            assert reader.sha(p / "design.json") == h
        assert (part / "states").resolve() == (ref / "states").resolve()
        x, y = [read(p / "cases.json") for p in (part, ref)]
        assert x.keys() == y.keys()
        for key, qs in x.items():
            assert key not in data and qs.keys() == y[key].keys()
            data[key] = {u: join(q, y[key][u]) for u, q in qs.items()}
            assert Counter(
                tuple(q["views"]["matched"]) for q in data[key].values()
            ) == Counter(tuple(q["views"]["rotated"]) for q in data[key].values())
            sources[key] = (part, ref)
    assert len(data) == 83 and sum(map(len, data.values())) == 1274
    return data, sources


def prepare(root):
    data, sources = collect(root)
    bins = [{}, {}]
    for k in sorted(data, key=lambda k: -len(data[k])):
        min(bins, key=lambda x: sum(map(len, x.values())))[k] = data[k]
    for j, part in enumerate(bins):
        out = root / f"qa-{j}"
        (out / "banks").mkdir(parents=True)
        for k in part:
            (out / "banks" / k).symlink_to(
                (sources[k][0] / "states" / k / "compressed.bin").resolve()
            )
        write(out / "queries.json", part)
        write(
            out / "protocol.json",
            {
                "model": str(reader.MODEL),
                "questions": sum(map(len, part.values())),
                "design": DESIGN,
                "at": reader.now(),
            },
        )
        freeze(out, design=DESIGN)
        print(j, len(part), sum(map(len, part.values())), flush=True)


def work(out, *, per_gpu="69GiB", reference=None, archive_loader=None, decode_frame=None):
    assert ROOT == out / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(out)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    reader.GPU_COUNT = 1
    reader.PER_GPU = per_gpu
    model = reader.Reader32()
    model.prefix = []
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert tokens == [[32], [33], [34], [35]]
    model.letters = [a[0] for a in tokens]
    torch = model.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    head = model.model.get_output_embeddings()
    assert head.bias is None and head.weight.dtype == torch.bfloat16
    taps = []

    def capture(layer, features, output):
        assert output.dtype == torch.bfloat16
        raw = output[0, -1, model.letters].float().tolist()
        proj = layer.weight[model.letters].float() @ features[0][0, -1].float()
        taps.append(
            {
                "original": raw,
                "projected": proj.tolist(),
                "roundtrip": proj.bfloat16().float().tolist(),
            }
        )

    hook = head.register_forward_hook(capture)
    done = 0
    planned = read(out / "protocol.json")["questions"]
    reuse = None
    if (out / "resume.json").exists():
        from script.resume_memory import Prefix

        reuse = Prefix(out)
    for key, qs in read(out / "queries.json").items():
        if archive_loader is None:
            _, times, images = load(out / "banks" / key, True)
            slots = 192
        else:
            slots, times, images = archive_loader(out / "banks" / key)
        pixels = dict(zip(times, images))
        assert len(pixels) == slots
        for u, q in qs.items():
            if reuse and reuse.restore(u):
                done += 1
                continue
            msg = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [q["prompt"]],
                "untimed_frames": True,
            }
            results = {}
            for a, seq in q["views"].items():
                frames = [{"time": f"{t:.3f}"} for t in sorted(seq)]
                rgb = [pixels[t] for t in seq]
                if decode_frame is not None:
                    rgb = [decode_frame(item) for item in rgb]
                z = model.letters_of(msg, frames, rgb)
                assert len(taps) == 1
                z.update(taps.pop(), presentation=seq)
                assert (
                    z["image_tokens"] == 1344
                    and tied(z["raw"]) == tied(z["original"])
                    and np.isfinite(z["projected"]).all()
                )
                if not done and not results:
                    if reference is not None:
                        assert (
                            a == "matched"
                            and reference["uid"] == u
                            and reference["times"] == seq
                        )
                        assert np.max(
                            np.abs(np.subtract(reference["raw"], z["raw"]))
                        ) <= 0.05 and tied(reference["raw"]) == tied(z["raw"])
                    check = model.letters_of(msg, frames, rgb)
                    assert len(taps) == 1 and taps.pop()["original"] == z["original"]
                    delta = float(np.max(np.abs(np.subtract(check["raw"], z["raw"]))))
                    assert delta <= 0.05
                    write(
                        folder / "gate.json",
                        {
                            "uid": u,
                            "delta": delta,
                            "letters": model.letters,
                            "image_tokens": z["image_tokens"],
                        },
                    )
                results[a] = z
            assert len({z["tokens"] for z in results.values()}) == 1
            write(folder / (u + ".json"), results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": planned,
                    "completed": done,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    hook.remove()
    assert done == planned


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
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
