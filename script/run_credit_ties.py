"""Re-score identical input ties without changing the stored BF16 benchmark answers."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_quality_scale import CLASSES, freeze, read, reader, write
from script.run_equal_ties import tied

ENTRY = "script/run_credit_ties.py"
DESIGN = "fe37629570beaa6f4ea2161861b5a328806745510044f78dfe007bb809cda53f"


def original(src, scale, j, uid, mode):
    if mode == "32b":
        return read(scale / f"qa-{j % 2}" / "shards/s0" / (uid + ".json"))
    base = ROOT / read(src / "design.json")["source"]
    low = read(base / f"qa-{j}" / "shards/s0" / (uid + ".json"))
    rec = read(src / f"qa-{j}" / "shards/s0" / (uid + ".json"))
    z = {"uniform": low["uniform"]}
    for arm in ("target", "greedy"):
        tag = rec[arm].get("reuse_pixels")
        z[arm] = rec[arm] if tag is None else z[tag]
    return z


def assemble(root, mode):
    assert reader.sha(root / "design.json") == DESIGN and mode in ("7b", "32b")
    spec = read(root / "design.json")
    src = (ROOT / spec["source"]).resolve()
    scale = (ROOT / spec["reader"]).resolve()
    ref = read((src if mode == "7b" else scale) / "report.json")
    assert ref["complete"]
    preds = {r["uid"]: r for r in ref["rows"]}
    data = {}
    cases = {}
    for i in range(2):
        frozen = scale / f"qa-{i}"
        reader.clean.verify(frozen)
        prompts = read(frozen / "queries.json")
        for j in (i, i + 2):
            part = src / f"qa-{j}"
            reader.clean.verify(part)
            for k, qs in read(part / "queries.json").items():
                for uid, old in qs.items():
                    q = prompts[k][uid]
                    assert (
                        uid not in data
                        and q["prompt"] == old["prompt"]
                        and preds[uid]["key"] == k
                    )
                    rec = original(src, scale, j, uid, mode)
                    seen = {}
                    raw = {}
                    lookup = {}
                    for arm in CLASSES:
                        item = rec[arm]
                        assert (
                            q["times"] == item["times"] == old["selections"]["target"]
                            and item["image_tokens"] == 1344
                        )
                        raw[arm] = item["raw"]
                        top = tied(raw[arm])
                        assert "ABCD"[min(top)] == preds[uid]["pred"][arm]
                        fingerprint = tuple(q["rgb"][arm])
                        if fingerprint in seen:
                            assert raw[arm] == raw[seen[fingerprint]]
                        if len(top) > 1:
                            if fingerprint not in seen:
                                cases.setdefault(k, []).append(
                                    {
                                        "uid": uid,
                                        "arm": arm,
                                        "raw": raw[arm],
                                        "rgb": list(fingerprint),
                                        "prompt": q["prompt"],
                                        "times": q["times"],
                                    }
                                )
                            lookup[arm] = seen.get(fingerprint, arm)
                        seen.setdefault(fingerprint, arm)
                    data[uid] = {"key": k, "raw": raw, "lookup": lookup}
    assert len(data) == 1096 and set(data) == set(preds)
    return data, cases


def prepare(root, mode):
    data, cases = assemble(root, mode)
    scale = ROOT / read(root / "design.json")["reader"]
    out = root / mode
    out.mkdir()
    for a in CLASSES:
        (out / a).mkdir()
    for k in cases:
        for a in CLASSES:
            (path,) = [p for p in scale.glob("qa-*") if (p / a / k).is_file()]
            (out / a / k).symlink_to((path / a / k).resolve())
    n = sum(map(len, cases.values()))
    write(out / "protocol.json", {"at": reader.now(), "mode": mode, "n": n})
    write(out / "cases.json", cases)
    write(root / (mode + "_raw.json"), data)
    freeze(out, design=DESIGN)
    print(mode, n, {a: sum(a in x["lookup"] for x in data.values()) for a in CLASSES})


def work(out):
    assert ROOT == out / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(out)
    cfg = read(out / "protocol.json")
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    reader.GPU_COUNT = 1
    if cfg["mode"] == "7b":
        reader.MODEL = reader.MODEL_7B
        reader.PER_GPU = "18GiB"
    else:
        reader.PER_GPU = "69GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    model.prefix = []
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert tokens == [[32], [33], [34], [35]]
    model.letters = [v[0] for v in tokens]
    torch = model.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    head = model.model.get_output_embeddings()
    assert head.bias is None and head.weight.dtype == torch.bfloat16
    taps = []

    def capture(layer, features, output):
        assert output.dtype == torch.bfloat16
        xx = features[0][0, -1].float()
        weight = layer.weight[model.letters].float()
        cast = weight @ xx
        taps.append(
            {
                "original": output[0, -1, model.letters].float().tolist(),
                "projected": cast.tolist(),
                "roundtrip": cast.bfloat16().float().tolist(),
            }
        )

    hook = head.register_forward_hook(capture)
    done = 0
    for k, records in read(out / "cases.json").items():
        banks = {
            a: cls.restore((out / a / k).read_bytes()) for a, cls in CLASSES.items()
        }
        for r in records:
            bank = banks[r["arm"]]
            ix = {t: i for i, t in enumerate(bank.times())}
            images = [bank.image(ix[t]) for t in r["times"]]
            assert [hashlib.sha256(x.tobytes()).hexdigest() for x in images] == r["rgb"]
            final = {
                "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                "prompts": [r["prompt"]],
            }
            y = model.letters_of(
                final, [{"time": f"{t:.3f}"} for t in r["times"]], images
            )
            assert y["image_tokens"] == 1344 and len(taps) == 1
            z = taps.pop()
            assert tied(y["raw"]) == tied(r["raw"]) == tied(z["original"])
            z["delta"] = float(np.max(np.abs(np.subtract(y["raw"], r["raw"]))))
            assert z["delta"] <= 0.05 and np.isfinite(z["projected"]).all()
            write(folder / (r["uid"] + "." + r["arm"] + ".json"), z)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": cfg["n"],
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    hook.remove()
    assert done == cfg["n"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"])
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.mode)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = (
            21504 if read(root / "protocol.json")["mode"] == "7b" else 79872
        )
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
