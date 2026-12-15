"""Independently score a 64-packet memory without seeing the other 128 at inference."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_long_reader import CLIP, features, read, reader, write
from script_core.capacity_curve import subgrids, top16
from script_core.equal_bytes import LIMIT
from script_core.long_memory import SLOT
from script_core.packet_stream import PacketStream
from script_core.sealed_index import HEADER, decode

ENTRY = "script/run_k64_recheck.py"


def unpack(path):
    data = path.read_bytes()
    assert len(data) == LIMIT
    state = PacketStream.restore(data, 64)
    assert state.n >= 64
    times = []
    images = []
    for j in range(64):
        off = 4 + j * SLOT
        t, n = HEADER.unpack_from(data, off)
        times.append(t / 1000)
        images.append(decode(data[off + 8 : off + 8 + n]))
    return times, images


def references(source, out, save=False):
    queries = {}
    refs = {}
    for i in range(5, 18):
        src = source / "test" / f"batch-{i:03}"
        reader.clean.verify(src)
        series = Path(read(src / "protocol.json")["source"])
        records = read(src / "sources.json")
        for key, qs in read(src / "cases.json").items():
            assert key not in queries
            data = (src / "states" / key / "compressed.bin").read_bytes()
            positions = subgrids(int.from_bytes(data[:4], "little"))["k64"]
            standalone = data[:4] + b"".join(
                data[4 + j * SLOT : 4 + (j + 1) * SLOT] for j in positions
            )
            path = out / "packets" / key
            if save:
                with path.open("xb") as w:
                    w.write(standalone)
            assert len(standalone) == LIMIT and path.read_bytes() == standalone
            times, _ = unpack(path)
            assert times == records[key]["grids"]["k64"]
            f = series / "qa" / src.name / "shards/s0" / (key + ".retrieval.json")
            assert reader.sha(f) == records[key]["score_sha"]
            matrix = read(f)
            assert matrix["uids"] == list(qs)
            queries[key] = {
                uid: q["prompt"].split("(A)")[0].strip() for uid, q in qs.items()
            }
            refs[key] = np.asarray(matrix["scores"])[:, positions]
            for uid, row in zip(qs, refs[key], strict=True):
                assert top16(times, row, range(64)) == qs[uid]["selections"]["k64"]
    assert len(queries) == 83 and sum(map(len, queries.values())) == 1274
    return queries, refs


def prepare(out, src):
    out.mkdir()
    (out / "packets").mkdir()
    queries, _ = references(src, out, True)
    write(out / "queries.json", queries)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "clip": str(CLIP),
            "questions": 1274,
            "bytes": LIMIT,
            "benchmark": "LVBench 005-017 standalone 64-image similarity replay",
        },
    )
    for d in ("script", "script_core"):
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = (
        list(out.glob("*.json"))
        + list((out / "runtime").rglob("*.py"))
        + list((out / "packets").glob("*"))
    )
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise RuntimeError("use the supervisor")
    reader.clean.verify(out)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    path = read(out / "protocol.json")["clip"]
    net = (
        CLIPModel.from_pretrained(
            path, torch_dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    for j, (key, qs) in enumerate(read(out / "queries.json").items(), 1):
        times, images = unpack(out / "packets" / key)
        scores = features(images, list(qs.values()), net, proc, torch)
        write(
            folder / (key + ".json"),
            {"uids": list(qs), "times": times, "scores": scores.tolist()},
        )
        write(
            folder / "progress.json",
            {
                "at": reader.now(),
                "completed": j,
                "planned": 83,
                "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
            },
        )


def report(out):
    reader.clean.verify(out)
    queries, refs = references(Path(read(out / "protocol.json")["source"]), out)
    assert queries == read(out / "queries.json")
    diffs = []
    changed = []
    for key, qs in queries.items():
        actual = read(out / "shards/s0" / (key + ".json"))
        times, _ = unpack(out / "packets" / key)
        assert times == actual["times"] and actual["uids"] == list(qs)
        for uid, original, row in zip(qs, refs[key], actual["scores"], strict=True):
            assert len(row) == 64 and np.isfinite(row).all()
            diffs.extend(abs(original - row))
            a, b = (top16(times, x, range(64)) for x in (original, row))
            if a != b:
                changed.append({"key": key, "uid": uid, "archive": a, "standalone": b})
    assert len(diffs) == 1274 * 64
    data = {
        "complete": True,
        "at": reader.now(),
        "scores": len(diffs),
        "changed_scores": int(np.count_nonzero(diffs)),
        "max_abs_delta": float(max(diffs)),
        "changed_lists": len(changed),
        "changes": changed,
    }
    write(out / "report.json", data)
    print({k: v for k, v in data.items() if k != "changes"})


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
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        report(root)
