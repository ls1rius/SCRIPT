"""Physical memory and encoding cost of batch-four delayed key writes."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_schedule import prepare, work
from script.run_live_index import lists, read, reader, tape, write
from script_core.packed_stream import MAXIMUM, ROOM, PackedStream

ENTRY = "script/run_packed_stream.py"
DESIGN = "02cd4c2dc42e2e1c97fe05031dc979d614c4408698c649421cf33fd70e853559"
POLICIES = ["single1", "batch1", "batch2", "single2"]


def replay(out, rec, policy, encode, sim):
    k = rec["key"]
    oracle = read(out / "ref/s0" / (k + ".json"))
    reference = {p["n"]: p for p in oracle["probes"]}
    assert all(p["differences"] == 0 for p in reference.values())
    x = PackedStream()
    eager = policy.startswith("single")
    writes = lost = peak = read_count = 0
    calls = []
    probes = []
    update = 0.0
    codes = []

    def count(images):
        calls.append(len(images))
        return encode(images)

    with (out / "tapes" / k).open("rb") as f:
        for packet in tape(f):
            start = time.perf_counter()
            n, d = x.push(packet, count, eager=eager)
            update += time.perf_counter() - start
            lost += d
            writes += n
            peak = max(peak, x.size)
            if x.n not in reference:
                continue
            state = x.dump()
            x = PackedStream.restore(state)
            assert x.dump() == state
            start = time.perf_counter()
            cost = x.flush(count)
            y = lists(sim(x.matrix()))
            elapsed = time.perf_counter() - start
            read_count += cost
            codes.append(x.codes())
            digest = hashlib.sha256(
                b"".join(v[:ROOM] for v in x.entries.values())
            ).hexdigest()
            assert cost <= 3 and (not eager or cost == 0)
            probes.append(
                {
                    "n": x.n,
                    "extra": cost,
                    "ms": elapsed * 1000,
                    "jpeg": digest,
                    "selected": y.tolist(),
                    "different": int(
                        (y != reference[x.n]["selected"]).any(axis=1).sum()
                    ),
                }
            )
    assert x.n == rec["n"] and len(probes) == len(reference)
    assert (
        writes + read_count == sum(calls) == rec["accepted"] - lost and peak <= MAXIMUM
    )
    path = out / "shards/s0" / (k + "." + policy + ".npy")
    np.save(path, np.stack(codes))
    return {
        "update_ms": update * 1000,
        "peak": peak,
        "probes": probes,
        "lost": lost,
        "writes": writes,
        "reads": read_count,
        "calls": len(calls),
        "max_batch": max(calls),
        "codes": reader.sha(path),
    }


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    records = read(out / "protocol.json")["captures"]
    folder = out / "shards/s0"
    stats = {}
    for policy in POLICIES:
        rows = []
        changed = changed_vectors = changed_bytes = total = 0
        for rec in records:
            k = rec["key"]
            item = read(folder / (k + "." + policy + ".json"))
            base = read(folder / (k + ".single1.json"))
            for left, right in zip(item["probes"], base["probes"], strict=True):
                assert left["n"] == right["n"] and left["jpeg"] == right["jpeg"]
                changed += int(
                    (np.asarray(left["selected"]) != right["selected"])
                    .any(axis=1)
                    .sum()
                )
                total += len(left["selected"])
            f = folder / (k + "." + policy + ".npy")
            assert reader.sha(f) == item["codes"]
            diff = np.load(f) != np.load(folder / (k + ".single1.npy"))
            changed_vectors += int(diff.any(axis=-1).sum())
            changed_bytes += int(diff.sum())
            rows.append(item)
        probes = [p for x in rows for p in x["probes"]]
        assert len(probes) == 50 and total == 600
        stats[policy] = {
            **{
                k: sum(r[k] for r in rows)
                for k in ("calls", "lost", "writes", "reads", "update_ms")
            },
            "query_ms": sum(p["ms"] for p in probes),
            "max_read": max(p["extra"] for p in probes),
            "peak": max(r["peak"] for r in rows),
            "vs_full": sum(p["different"] for p in probes),
            "vs_single": changed,
            "changed_vectors": changed_vectors,
            "changed_bytes": changed_bytes,
        }
    write(out / "report.json", {"at": reader.now(), "complete": True, "stats": stats})
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), design=DESIGN)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root, runner=replay, policies=POLICIES)
    else:
        report(root)
