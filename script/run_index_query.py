"""Isolated queries over a sealed visual memory. Reopen and read the keys each time."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.sealed_index import Index

DESIGN = "33090c0bd2ec862468cf1ae443924d690ab3ef392d9e7d775737db78a1e2393e"
ENTRY = "script/run_index_query.py"


def prepare(out, src):
    assert reader.sha(out.parent / "design.json") == DESIGN and not out.exists()
    reader.clean.verify(src)
    assert read(src / "reopen.json")["changed"] == 0
    out.mkdir()
    (out / "index").symlink_to(src / "index", target_is_directory=True)
    (out / "previous").symlink_to(src / "shards/s0", target_is_directory=True)
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    shutil.copyfile(src / "queries.json", out / "queries.json")
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "clip": read(src / "protocol.json")["clip"],
            "design": DESIGN,
        },
    )
    files = []
    for key, b in read(out / "previous/builds.json").items():
        path = out / "index" / (key + ".idx")
        assert reader.sha(path) == b["sha"]
        files.extend([path, out / "previous" / (key + ".json")])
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


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    spec = read(out / "protocol.json")
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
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

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def query(path, stem):
        start = clock()
        t = proc(
            text=[stem],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=77,
        ).to("cuda")
        q = F.normalize(net.get_text_features(**t).float())
        t1 = clock()
        with path.open("rb") as f:
            bank = Index(f)
            keys = F.normalize(
                torch.from_numpy(bank.keys().copy()).to("cuda", dtype=torch.float32)
            )
            row = (q @ keys.T).cpu().numpy()[0]
            t2 = clock()
            frames = bank.get(row)
            assert bank.decodes == 16
        t3 = clock()
        padded = proc(
            text=[stem],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=77,
        ).to("cuda")
        q2 = F.normalize(net.get_text_features(**padded).float())
        alt = (q2 @ keys.T).cpu().numpy()[0]
        return {
            "scores": row.tolist(),
            "padded": alt.tolist(),
            "times": [s for s, _ in frames],
            "vector": q.cpu().numpy()[0].tolist(),
            "ms": [1000 * z for z in [t1 - start, t2 - t1, t3 - t2, t3 - start]],
        }

    n = 0
    with torch.inference_mode():
        for k, qs in read(out / "queries.json").items():
            rows = {
                uid: query(out / "index" / (k + ".idx"), stem)
                for uid, stem in qs.items()
            }
            write(folder / (k + ".json"), rows)
            n += len(rows)
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": n,
                    "planned": 1549,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert n == 1549


def top(x):
    return sorted(np.argsort(-x, kind="stable")[:16].tolist())


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    ms = []
    comparisons = {"scores": [], "padded": []}
    for k, qs in read(out / "queries.json").items():
        prev = read(out / "previous" / (k + ".json"))
        current = read(out / "shards/s0" / (k + ".json"))
        assert list(current) == prev["uid"] == list(qs)
        with (out / "index" / (k + ".idx")).open("rb") as f:
            idx = Index(f)
            times = [idx.record(i)[0] / 1000 for i in range(192)]
        for old, uid in zip(prev["scores"], qs):
            v = current[uid]
            ms.append(v["ms"])
            ref = np.array(old)
            a = top(ref)
            diff = np.sort(ref)
            for name, rows in comparisons.items():
                d = np.array(v[name])
                assert d.shape == (192,) and np.isfinite(d).all()
                b = top(d)
                if name == "scores":
                    assert v["times"] == [times[i] for i in b]
                rows.append(
                    {
                        "key": k,
                        "uid": uid,
                        "n_changed": int((ref != d).sum()),
                        "max_delta": float(abs(ref - d).max()),
                        "missing": 16 - len(set(a) & set(b)),
                        "gap": float(diff[-16] - diff[-17]),
                    }
                )
    assert len(ms) == 1549
    result = {
        "at": reader.now(),
        "queries": len(ms),
        "decodes": 16 * len(ms),
        "ms_labels": ["text", "index", "sort_decode", "all"],
        "mean_ms": np.mean(ms, axis=0).tolist(),
        "percentile_50_95_99_ms": np.percentile(ms, [50, 95, 99], axis=0).tolist(),
    }
    for name, rows in comparisons.items():
        changed = [x for x in rows if x["missing"]]
        result[name] = {
            "changed": len(changed),
            "differences": sum(x["missing"] for x in rows),
            "n_changed_scores": sum(x["n_changed"] for x in rows),
            "max_delta": max(x["max_delta"] for x in rows),
            "items": changed,
        }
    write(out / "report.json", result)
    print(
        {
            k: ({n: s for n, s in v.items() if n != "items"} if k in comparisons else v)
            for k, v in result.items()
        }
    )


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
