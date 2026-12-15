"""Replay a locked stream, audit batched and isolated text, export current states."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import (
    HEADER,
    LIMIT,
    PooledKey8,
    freeze,
    positions,
    read,
    reader,
    schedule,
    tape,
    top16,
    write,
)
from script_core.delay_protocol import PILOT, profile
from script_core.prefix_probe import NEUTRAL, options, rank

ENTRY = "script/cache_prefix_probes.py"
DESIGN = "96d2a6d1cc0acadcdf7410630cc83399c63331d2d5761c7b26222361df57f630"


def prepare(out, src, design=DESIGN, spec=PILOT):
    reader.clean.verify(src)
    assert profile(src) == spec and read(src / "report.json")["endpoint_changes"] == 0
    p = read(src / "protocol.json")
    archive = Path(read(Path(p["source"]) / "protocol.json")["key8"])
    cases = read(src / "cases.json")
    out.mkdir()
    (out / "tapes").mkdir()
    seen = set()
    for part in sorted(archive.glob("part-*")):
        reader.clean.verify(part)
        for k, qs in read(part / "queries.json").items():
            if k not in cases:
                continue
            assert k not in seen
            seen.add(k)
            c = cases[k]
            c["options"] = {
                u: options(c["stems"][u], qs[u]["prompt"]) for u in c["early"]
            }
            (out / "tapes" / k).symlink_to((src / "tapes" / k).resolve())
    assert seen == set(cases)
    write(out / "cases.json", cases)
    write(
        out / "protocol.json", {"at": reader.now(), "src": str(src), "clip": p["clip"]}
    )
    freeze(out, design=design)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    path = read(out / "protocol.json")["clip"]
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    def query(texts):
        tok = proc(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        return F.normalize(net.get_text_features(**tok).float())

    cases = read(out / "cases.json")
    with torch.inference_mode():
        generic = query(list(NEUTRAL))
        for i, (k, c) in enumerate(cases.items(), 1):
            folder_k = folder / k
            folder_k.mkdir()
            x = PooledKey8()
            events = schedule(c)
            events[c["n"]] = [(u, "end") for u in c["early"]]
            uids = list(c["stems"])
            batch = query(list(c["stems"].values()))
            hashes = {}
            results = {u: {} for u in c["early"]}
            peak = 0
            with (out / "tapes" / k).open("rb") as f:
                for packet in tape(f):
                    if packet is not None:
                        assert HEADER.unpack_from(packet)[0] // 1000 == x.n
                    x.push(packet, encode)
                    peak = max(peak, x.size)
                    if x.n not in events:
                        continue
                    x.flush(encode)
                    peak = max(peak, x.size)
                    blob = x.dump()
                    state = folder_k / f"{x.n}.bin"
                    state.write_bytes(blob)
                    hashes[state.name] = reader.sha(state)
                    x = PooledKey8.restore(blob)
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in x.entries.values()
                    ]
                    keys = F.normalize(
                        torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32)
                    )
                    ref = (batch @ keys.T).cpu().numpy()
                    for u, a in events[x.n]:
                        idx = (
                            range(192)
                            if a == "end"
                            else positions(list(x.entries), c["early"][u], a)
                        )
                        chosen = top16(times, ref[uids.index(u)], idx)
                        if a == "S600":
                            results[u][a] = {"batch": chosen}
                            continue
                        solo = query([c["stems"][u]])
                        cand = query(c["options"][u])
                        sim = (
                            torch.cat([vec @ keys.T for vec in (solo, cand, generic)])
                            .cpu()
                            .numpy()
                        )
                        data = folder_k / f"{u}-{a}.npy"
                        np.save(data, sim, allow_pickle=False)
                        hashes[data.name] = reader.sha(data)
                        results[u][a] = {
                            "n": x.n,
                            "batch": chosen,
                            "chosen": rank(times, sim),
                            "max_delta": float(
                                np.abs(ref[uids.index(u)] - sim[0]).max()
                            ),
                        }
            assert x.n == c["n"] and peak <= LIMIT
            write(
                folder / (k + ".json"),
                {"rows": results, "peak": peak, "hashes": hashes},
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": i,
                    "planned": len(cases),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.src.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
