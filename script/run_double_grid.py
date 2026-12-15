"""Replay fixed-budget 384-slot streams from archived 1 Hz inputs."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import CLIP, Key8, freeze, read, reader, spread, tape, write
from script_core.double_grid import COUNT, HEADER, DoubleGrid
from script_core.nested_memory import rank

DESIGN = "a154d59ecb281ef460693f2f819cfef8d1b2fe6f6d6873d58de25c38e08c1d88"
ENTRY = "script/run_double_grid.py"


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = (ROOT / spec["source"] / "gpu").resolve()
    reader.clean.verify(src)
    qs = read(src / "queries.json")
    alt = src / "shards/s0"
    builds = read(alt / "builds.json")
    data = {}
    for d in spec["tapes"]:
        for f in (ROOT / d).glob("*.capture.json"):
            c = read(f)
            k = c["key"]
            assert c["n"] == builds[k]["n"] and k not in data
            data[k] = {
                "n": c["n"],
                "sha": c["sha"],
                "old": builds[k]["sha"],
                "path": str(f.with_name(k + ".tape").resolve()),
            }
    assert len(data) == 83 and set(data) == set(qs)
    for j in range(4):
        out = root / f"gpu-{j}"
        out.mkdir()
        cases = {k: data[k] for k in sorted(data, key=lambda k: data[k]["n"])[j::4]}
        write(
            out / "protocol.json",
            {"at": reader.now(), "source": str(alt), "clip": str(CLIP), "cases": cases},
        )
        write(out / "queries.json", {k: qs[k] for k in cases})
        freeze(out, design=DESIGN)


def replay(case, encode, check):
    path = Path(case["path"])
    assert reader.sha(path) == case["sha"]
    n = case["n"]
    want = set(spread(n, COUNT))
    records = []
    if check:
        online = DoubleGrid()
    accepted = 0
    with path.open("rb") as f:
        for i, p in enumerate(tape(f)):
            assert p and HEADER.unpack_from(p)[0] // 1000 == i
            if i in want:
                records.append(p)
            if check:
                accepted += int(online.push(p, encode))
                if (i + 1) % 300 == 0:
                    online = DoubleGrid.restore(online.storage)
        assert i + 1 == n
    bank = DoubleGrid.endpoint(n, records, encode)
    if check:
        assert bank.storage == online.storage
    return bank, accepted


def work(out):
    assert ROOT == out / "runtime" and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    spec = read(out / "protocol.json")
    alt = Path(spec["source"])
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    model = (
        CLIPModel.from_pretrained(
            spec["clip"], dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        spec["clip"], local_files_only=True, use_fast=False
    )

    def encode(image):
        pixels = proc(images=[image], return_tensors="pt").pixel_values.to(
            "cuda", dtype=model.dtype
        )
        return model.get_image_features(pixel_values=pixels)[0].cpu().numpy()

    cases = spec["cases"]
    with torch.inference_mode():
        for i, (k, c) in enumerate(cases.items()):
            bank, accepted = replay(c, encode, i == 0)
            dest = folder / (k + ".bin")
            dest.write_bytes(bank.storage)
            old = alt / (k + ".key8")
            assert reader.sha(old) == c["old"]
            ref = Key8.restore(old.read_bytes())
            times = bank.times()
            sub = sorted(
                sorted(range(COUNT), key=lambda j, times=times: rank(int(times[j])))[
                    :192
                ]
            )
            assert ref.times() == [times[j] for j in sub]
            delta = np.abs(ref.matrix().astype(int) - bank.matrix()[sub])
            assert not delta.any(), (k, delta.max(), delta.sum())
            write(
                folder / (k + ".build.json"),
                {
                    "n": bank.n,
                    "sha": reader.sha(dest),
                    "sub": sub,
                    "accepted": accepted,
                    "checked": i == 0,
                },
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "stage": "build",
                    "completed": i + 1,
                    "planned": len(cases),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
        del bank, ref
        for i, (k, qs) in enumerate(read(out / "queries.json").items()):
            x = DoubleGrid.restore((folder / (k + ".bin")).read_bytes())
            tok = proc(
                text=list(qs.values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(model.get_text_features(**tok).float())
            keys = F.normalize(
                torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32)
            )
            scores = (text @ keys.T).cpu().numpy()
            assert np.isfinite(scores).all() and scores.shape == (len(qs), COUNT)
            old = read(alt / (k + ".json"))
            sub = read(folder / (k + ".build.json"))["sub"]
            assert old["uids"] == list(qs)
            diff = float(np.max(abs(scores[:, sub] - old["key8"])))
            write(
                folder / (k + ".json"),
                {
                    "uids": list(qs),
                    "scores": scores.tolist(),
                    "max_diff": diff,
                    "times": x.times(),
                },
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "stage": "retrieval",
                    "completed": i + 1,
                    "planned": len(cases),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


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
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
