"""Evaluate a causal, incrementally keyed image cache at arbitrary prefixes."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_live_index import DESIGN
from script.run_long_reader import CLIP, read, reader, write
from script_core.live_index import LiveIndex, batch, tape
from script_core.long_memory import CAPACITY, COUNT, SLOT
from script_core.sealed_index import BATCH, HEADER

ENTRY = "script/run_live_index.py"


def prepare(series, out):
    study = out.parent
    assert reader.sha(study / "design.json") == DESIGN and not out.exists()
    captures = read(study / "captures.json")
    keys = [r["key"] for r in captures]
    assert keys == ["Aiem1w_TvaA", "KLIa2UaE2KE"]
    out.mkdir()
    files = []
    for sub in ["tapes", "fixed", "probes"]:
        (out / sub).mkdir()
    for record in captures:
        key = record["key"]
        (src,) = [
            p.parent
            for p in (series / "qa").glob("batch-*/protocol.json")
            if key in read(p)["keys"]
        ]
        reader.clean.verify(src)
        tape_file = study / (key + ".tape")
        fixed = series / "states" / key / "compressed.bin"
        assert (
            reader.sha(tape_file) == record["sha"]
            and reader.sha(fixed) == record["fixed"]
        )
        for folder, path, digest in [
            ("tapes", tape_file, record["sha"]),
            ("fixed", fixed, record["fixed"]),
        ]:
            f = out / folder / key
            f.symlink_to(path)
            assert reader.sha(f) == digest
            files.append(f)
        queries = read(src / "queries.json")[key]
        probes = {k: q["query"] for k, q in queries.items()}
        ref = read(src / "shards/s0" / (key + ".retrieval.json"))
        assert ref["uids"] == list(probes)
        dest = out / "probes" / (key + ".json")
        write(dest, {"questions": probes, "reference_scores": ref["scores"]})
        files.append(dest)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "captures": captures,
            "design": DESIGN,
            "capacity": CAPACITY,
            "clip": str(CLIP),
        },
    )
    shutil.copyfile(study / "design.json", out / "design.json")
    for d in ["script", "script_core"]:
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files += list(out.glob("*.json")) + list((out / "runtime").rglob("*.py"))
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def lists(matrix):
    return np.sort(np.argsort(-matrix, kind="stable", axis=1)[:, :16], axis=1)


def probe(serialized, encode, similarity):
    # The writer's input is immutable. Scoring uses only a round-tripped state.
    x = LiveIndex.restore(serialized)
    assert x.dump() == serialized and len(x.records) == COUNT
    fast = x.retrieve_keys(encode)
    observed = similarity(fast)
    jpeg = list(x.records.values())
    full = np.concatenate(
        [batch(jpeg[j : j + BATCH], encode) for j in range(0, COUNT, BATCH)]
    )
    expected = similarity(full)
    a, b = lists(observed), lists(expected)
    assert np.isfinite(observed).all() and np.isfinite(expected).all()
    return {
        "n": x.n,
        "valid": len(x.keys),
        "extra": len(x.pending),
        "encodes_padded": ((len(x.pending) + BATCH - 1) // BATCH) * BATCH,
        "bytes": x.size,
        "queries": len(a),
        "differences": int((a != b).any(axis=1).sum()),
        "max_delta": float(abs(observed - expected).max()),
        "different_values": int((full != fast).sum()),
        "selected": a.tolist(),
    }


def check_last(x, fixed, probes, reference):
    buf = fixed.read_bytes()
    assert x.n == int.from_bytes(buf[:4], "little")
    for j, p in enumerate(x.records.values()):
        start = 4 + j * SLOT
        assert (
            HEADER.unpack_from(buf, start)[1] == len(p) - 8
            and buf[start : start + len(p)] == p
        )
    return int(
        (np.asarray(probes[-1]["selected"]) != lists(np.array(reference)))
        .any(axis=1)
        .sum()
    )


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise RuntimeError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    spec = read(out / "protocol.json")
    net = (
        CLIPModel.from_pretrained(
            spec["clip"], local_files_only=True, torch_dtype=torch.float16
        )
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(
        spec["clip"], local_files_only=True, use_fast=False
    )

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    with torch.inference_mode():
        for rec in spec["captures"]:
            key = rec["key"]
            obj = read(out / "probes" / (key + ".json"))
            tokens = proc(
                text=list(obj["questions"].values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(net.get_text_features(**tokens).float())

            def sim(y, queries=text):
                features = F.normalize(
                    torch.from_numpy(y).to("cuda", dtype=torch.float32)
                )
                return (queries @ features.T).cpu().numpy()

            x = LiveIndex()
            curve = []
            probes = []
            total = dropped = admitted = 0
            with (out / "tapes" / key).open("rb") as f:
                for packet in tape(f):
                    cost, evicted = x.push(packet, encode)
                    admitted += int(packet is not None)
                    total += cost
                    dropped += evicted
                    curve.append(
                        [x.n, x.size, len(x.keys), len(x.pending), total, dropped]
                    )
                    if x.n == COUNT or x.n % 300 == 0:
                        state = x.dump()
                        probes.append(probe(state, encode, sim))
                        assert state == x.dump()
                        write(
                            folder / "progress.json",
                            {
                                "at": reader.now(),
                                "key": key,
                                "completed": x.n,
                                "planned": rec["n"],
                                "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                            },
                        )
            assert x.n == rec["n"] and admitted == rec["accepted"]
            if probes[-1]["n"] != x.n:
                probes.append(probe(x.dump(), encode, sim))
            drift = check_last(x, out / "fixed" / key, probes, obj["reference_scores"])
            (folder / (key + ".live")).write_bytes(x.dump())
            write(
                folder / (key + ".json"),
                {
                    "accepted": admitted,
                    "qa": len(text),
                    "archived_mismatches": drift,
                    "probes": probes,
                    "curve": curve,
                },
            )


def report(out):
    reader.clean.verify(out)
    folder = out / "shards/s0"
    assert reader.sha(out / "design.json") == DESIGN
    rows = {}
    for rec in read(out / "protocol.json")["captures"]:
        key = rec["key"]
        info = read(folder / (key + ".json"))
        x = LiveIndex.restore((folder / (key + ".live")).read_bytes())
        a = np.array(info["curve"])
        probes = info["probes"]
        assert x.n == len(a) == rec["n"] and np.array_equal(
            a[:, 0], np.arange(1, x.n + 1)
        )
        assert a[:, 1].max() <= CAPACITY and np.array_equal(
            a[:, 2] + a[:, 3], np.minimum(a[:, 0], COUNT)
        )
        assert [p["n"] for p in probes] == sorted(
            {COUNT, *range(300, x.n + 1, 300), x.n}
        )
        assert all(
            p["bytes"] == a[p["n"] - 1, 1] and p["queries"] == info["qa"]
            for p in probes
        )
        rows[key] = {
            "n": x.n,
            "peak_bytes": int(a[:, 1].max()),
            "admitted": info["accepted"],
            "writes": int(a[-1, 4]),
            "index_evictions": int(a[-1, 5]),
            "first_full": int(a[COUNT - 1, 3]),
            "missing_after_fill": np.percentile(
                a[COUNT - 1 :, 3], [0, 50, 95, 100]
            ).tolist(),
            "queries": sum(p["queries"] for p in probes),
            "checkpoints": len(probes),
            "pending": sum(p["extra"] > 0 for p in probes),
            "probe_cost_padded": sum(p["encodes_padded"] for p in probes),
            "probe_cost_scan": len(probes) * COUNT,
            "changed": sum(p["differences"] for p in probes),
            "max_delta": max(p["max_delta"] for p in probes),
            "different_values": sum(p["different_values"] for p in probes),
            "archived_changes": info["archived_mismatches"],
        }
    write(out / "report.json", {"at": reader.now(), "videos": rows, "complete": True})
    print(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--series", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.series.resolve(), root)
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
