"""Measure whether intermediate questions alter codes at future checkpoints."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_schedule import prepare, work
from script.run_live_index import lists, read, reader, tape, write
from script_core.packed_stream import ROOM, PackedStream

ENTRY = "script/run_packed_history.py"
DESIGN = "f23fa60216f4aa394f021bc56019a6a5bc427ccf580bba5dc569856da2c8c478"
NAMES = ["short_sparse", "short_dense", "pad_sparse", "pad_dense", "preview"]


def replay(out, rec, step, encode, sim):
    k = rec["key"]
    first = read(out / "protocol.json")["captures"][0]["key"]
    step = int(step)
    name = NAMES[step if k == first else -1 - step]
    probes = {p["n"]: p for p in read(out / "ref/s0" / (k + ".json"))["probes"]}
    x = PackedStream()
    calls = []

    def count(images):
        calls.append(len(images))
        return encode(images)

    def on_query(images):
        n = len(images)
        if name.startswith("short"):
            return count(images)
        return count(images + [images[-1]] * (4 - n))[:n]

    results = []
    codes = []
    lost = written = used = extra = peak = queries = 0
    with (out / "tapes" / k).open("rb") as f:
        for packet in tape(f):
            size, drop = x.push(packet, count)
            lost += drop
            written += size
            common = x.n in probes
            if not common and not (
                name.endswith("dense") and x.n >= 192 and x.n % 150 == 0
            ):
                continue
            queries += 1
            state = x.dump()
            y = PackedStream.restore(state)
            assert y.dump() == state
            before = len(calls)
            real = y.flush(on_query)
            cost = sum(calls[before:])
            assert 0 <= real <= 3 and real <= cost <= 4
            peak = max(peak, cost)
            extra += cost
            used += real
            if name != "preview":
                x = y
            else:
                assert x.dump() == state
            if common:
                choices = lists(sim(y.matrix()))
                assert choices.shape == (probes[y.n]["queries"], 16)
                codes.append(y.codes())
                results.append(
                    {
                        "n": y.n,
                        "jpeg": hashlib.sha256(
                            b"".join(v[:ROOM] for v in y.entries.values())
                        ).hexdigest(),
                        "selected": choices.tolist(),
                    }
                )
    assert x.n == rec["n"] and len(results) == len(probes)
    assert written + extra == sum(calls)
    assert rec["accepted"] == written + lost + (
        len(x.pending) if name == "preview" else used
    )
    dest = out / "shards/s0" / (k + "." + name + ".npy")
    np.save(dest, np.stack(codes))
    return {
        "name": name,
        "probes": results,
        "sha": reader.sha(dest),
        "calls": len(calls),
        "encodes": sum(calls),
        "max_read": peak,
        "read_encodes": extra,
        "real_reads": used,
        "lost": lost,
        "queries": queries,
    }


def report(out, prior):
    reader.clean.verify(out)
    reader.clean.verify(prior)
    assert reader.sha(out / "design.json") == DESIGN
    assert read(prior / "report.json")["complete"]
    folder = out / "shards/s0"
    stats = {}
    pairs = {}
    for rec in read(out / "protocol.json")["captures"]:
        k = rec["key"]
        data = {}
        arrays = {}
        for i in range(len(NAMES)):
            x = read(folder / (k + "." + str(i) + ".json"))
            name = x["name"]
            data[name] = x
            f = folder / (k + "." + name + ".npy")
            assert reader.sha(f) == x["sha"]
            arrays[name] = np.load(f)
            for a in (
                "calls",
                "encodes",
                "read_encodes",
                "real_reads",
                "lost",
                "queries",
            ):
                stats.setdefault(name, {}).setdefault(a, 0)
                stats[name][a] += x[a]
            stats[name]["max_read"] = max(stats[name].get("max_read", 0), x["max_read"])
        assert set(data) == set(NAMES)
        old = prior / "shards/s0"
        for alias in ("batch1", "single1", "batch2", "single2"):
            data[alias] = read(old / (k + "." + alias + ".json"))
            f = old / (k + "." + alias + ".npy")
            assert reader.sha(f) == data[alias]["codes"]
            arrays[alias] = np.load(f)
        data["full"] = read(out / "ref/s0" / (k + ".json"))
        for a, b in [
            ("short_sparse", "batch1"),
            ("short_sparse", "short_dense"),
            ("pad_sparse", "pad_dense"),
            ("pad_sparse", "preview"),
            ("pad_dense", "preview"),
            ("short_sparse", "pad_sparse"),
            ("batch1", "batch2"),
            ("single1", "single2"),
            ("batch1", "single1"),
            ("batch1", "full"),
            ("single1", "full"),
            ("pad_sparse", "full"),
        ]:
            record = pairs.setdefault(
                a + "_vs_" + b,
                {
                    "changed_vectors": 0 if b != "full" else None,
                    "changed_sets": 0,
                    "questions": 0,
                    "missing": 0,
                    "max_missing": 0,
                },
            )
            if b != "full":
                assert arrays[a].shape == arrays[b].shape == (25, 192, 576)
                record["changed_vectors"] += int(
                    (arrays[a] != arrays[b]).any(axis=-1).sum()
                )
            for left, r in zip(data[a]["probes"], data[b]["probes"], strict=True):
                assert left["n"] == r["n"]
                if b != "full":
                    assert left["jpeg"] == r["jpeg"]
                for s, t in zip(left["selected"], r["selected"], strict=True):
                    assert (
                        len(set(s)) == len(set(t)) == 16
                        and s == sorted(s)
                        and t == sorted(t)
                    )
                    d = len(set(s) - set(t))
                    record["changed_sets"] += int(d > 0)
                    record["questions"] += 1
                    record["missing"] += d
                    record["max_missing"] = max(d, record["max_missing"])
    assert all(v["questions"] == 600 for v in pairs.values())
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "counts": stats,
            "pairs": pairs,
            "prior": str(prior),
        },
    )
    print(stats, pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--prior", type=Path)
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
        work(root, runner=replay, policies=list(map(str, range(len(NAMES)))))
    else:
        report(root, a.prior.resolve())
