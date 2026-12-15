"""Untimed 192 compact vs 64 high-quality slots at a common byte limit."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_compact_eva import build, load_small
from script.run_capacity_scale import freeze, read, reader, work, write
from script.run_k64_recheck import unpack
from script.run_mid_capacity import LEASE, joined
from script_core.capacity_curve import rotate, top16

DESIGN = "3ad76a57d123acfe01df93088df696bbd1e061f23a5b2d3f15948be8a954a5a2"
ENTRY = "script/run_equal_scale.py"


def archive(path):
    if path.name == "_control64":
        return (64, *unpack(path))
    _, ts, im = load_small(path)
    return 192, ts, im


def align(k, qs, group, check):
    assert set(qs) == set(group) == set(check["uids"])
    donors = rotate(k, list(qs))
    scores = dict(zip(check["uids"], check["scores"], strict=True))
    result = {}
    for u, q in qs.items():
        a = group[u]
        assert q["prompt"] == a["prompt"]
        v = a["views"]
        assert v["rot_clip"] == group[donors[u]]["views"]["clip"]
        assert q["views"]["donor64"] == qs[donors[u]]["views"]["mid"]
        assert q["views"]["mid"] == top16(check["times"], scores[u], range(64))
        result[u] = {
            "prompt": q["prompt"],
            "views": {"compact": v["clip"], "donor_compact": v["rot_clip"]},
        }
    return result


def tasks(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    mid, low, bank = [ROOT / spec[k] for k in ("mid", "low", "standalone")]
    assert reader.sha(mid / "report.json") == spec["mid_sha"]
    assert reader.sha(low / "retrieval.json") == spec["low_sha"]
    reader.clean.verify(bank)
    assert read(bank / "report.json")["changed_lists"] == 0
    parts, links = joined(mid)
    compact, ledger = build(low)
    assert ledger == read(low / "ledger.json")
    bykey = {
        k: (v, p / "data" / (k + ".small"))
        for groups, p in compact
        for k, v in groups.items()
    }
    for i, (chunk, old) in enumerate(parts):
        first = next(iter(chunk))
        u = next(iter(chunk[first]))
        q = chunk[first][u]
        jobs = {
            "_control64": {
                "control64": {
                    "prompt": q["prompt"],
                    "views": {"matched": q["views"]["mid"]},
                }
            }
        }
        paths = {"_control64": bank / "packets" / first}
        for key, qs in chunk.items():
            group, paths[key] = bykey.pop(key)
            check = read(bank / "shards/s0" / (key + ".json"))
            jobs[key] = align(key, qs, group, check)
        yield i, mid, old, links, jobs, paths, u
    assert not bykey


def prepare(root):
    for i, mid, _, _, jobs, paths, u in tasks(root):
        for size, lease in LEASE.items():
            d = root / f"{size}-{i}"
            (d / "banks").mkdir(parents=True)
            for key, path in paths.items():
                (d / "banks" / key).symlink_to(path.resolve(strict=True))
            ref = read(mid / f"{size}-{i}/shards/s0" / (u + ".json"))["mid"]
            assert (
                ref["presentation"]
                == jobs["_control64"]["control64"]["views"]["matched"]
            )
            write(
                d / "reference.json",
                {"uid": "control64", "times": ref["presentation"], "raw": ref["raw"]},
            )
            write(d / "queries.json", jobs)
            write(
                d / "protocol.json",
                {
                    "size": size,
                    "i": i,
                    "model": str(reader.MODEL if size == "32b" else reader.MODEL_7B),
                    "lease": lease,
                    "questions": sum(map(len, jobs.values())),
                    "at": reader.now(),
                },
            )
            freeze(d, design=DESIGN)
            print(d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    else:
        assert reader.sha(root / "design.json") == DESIGN
        cfg = read(root / "protocol.json")
        size = cfg["size"]
        if a.cmd == "supervise":
            assert a.gpu
            reader.GPU_COUNT = 1
            reader.ROOT = root / "runtime"
            reader.ENTRY = ENTRY
            reader.LEASE_MIB = LEASE[size]
            reader.supervise(root, list(a.gpu))
        else:
            if size == "7b":
                reader.MODEL = reader.MODEL_7B
            assert str(reader.MODEL) == cfg["model"]
            work(
                root,
                per_gpu="18GiB" if size == "7b" else "69GiB",
                reference=read(root / "reference.json"),
                archive_loader=archive,
            )
