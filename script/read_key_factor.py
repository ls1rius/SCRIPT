"""Reconstruct both diagonals of the batch-by-codec design before adding off-diagonals."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_scores import evidence
from script.read_pack6_shift import build as old_build
from script.read_pack6_shift import work
from script.run_key_factor import ARMS, DESIGN, freeze, read, reader, write
from script_core.equal_bytes import SMALL
from script_core.order_cross import video_interval
from script_core.packed_stream import ROOM, PackedStream
from script_core.packet_key8 import Key8

ENTRY = "script/read_key_factor.py"


def assign(known, choices):
    mapping = {tuple(y["times"]): a for a, y in known.items()}
    refs = {}
    new = {}
    for a in ("i1", "m4", "i4", "m1"):
        t = choices[a]
        if len(t) != 16 or sorted(set(t)) != t:
            raise ValueError("bad frame sequence")
        if a in ("i1", "m4"):
            if known[a]["times"] != t:
                raise ValueError("diagonal drift")
            refs[a] = a
            continue
        if tuple(t) not in mapping:
            mapping[tuple(t)] = a
            new[a] = t
        refs[a] = mapping[tuple(t)]
    return new, refs


def build(src, j):
    p = read(src / "protocol.json")
    mix = Path(p["source"])
    base = Path(p["key8"])
    old = base / f"part-{j}"
    extra = mix / old.name
    for part in (old, extra):
        reader.clean.verify(part)
    tasks, routes, _ = old_build(mix / "gpu", old)
    assert tasks == read(extra / "cases.json")
    cases = {}
    gate = None
    lookup = {}
    for key, items in read(old / "queries.json").items():
        rec = read(src / "shards/s0" / (key + ".json"))
        assert list(items) == rec["uids"]
        state = PackedStream.restore((src / "data" / (key + ".packed")).read_bytes())
        bank = Key8.restore((old / "banks" / key).read_bytes())
        assert state.n == bank.n and not state.pending
        assert b"".join(v[:ROOM] for v in state.entries.values()) == b"".join(
            bank.storage[4 + i * SMALL : 4 + i * SMALL + ROOM] for i in range(192)
        )
        for i, (uid, q) in enumerate(items.items()):
            anchor = read(old / "shards/s0" / (uid + ".json"))["key8"]
            results = {"key8": anchor}
            if uid in tasks.get(key, {}):
                assert tasks[key][uid]["prompt"] == q["prompt"]
                results.update(read(extra / "shards/s0" / (uid + ".json")))
            known = {
                "i1": anchor,
                "m4": results[routes[uid]["A"]],
                "short": results[routes[uid]["B"]],
            }
            choices = {a: rec["choices"][a][i] for a in ARMS}
            new, refs = assign(known, choices)
            lookup[uid] = (key, known, choices, refs)
            if new:
                cases.setdefault(key, {})[uid] = {
                    "prompt": q["prompt"],
                    "selections": new,
                }
                if not gate:
                    gate = {
                        "uid": uid,
                        "key": key,
                        "times": anchor["times"],
                        "raw": anchor["raw"],
                    }
    assert gate is not None
    return cases, gate, lookup


def prepare(root):
    src = root / "gpu"
    reader.clean.verify(src)
    assert (
        read(src / "report.json")["exact"] and reader.sha(src / "design.json") == DESIGN
    )
    for j in range(3):
        out = root / f"part-{j}"
        cases, gate, _ = build(src, j)
        out.mkdir()
        (out / "data").mkdir()
        for k in cases:
            (out / "data" / k).symlink_to(src / "data" / (k + ".packed"))
        write(
            out / "protocol.json",
            {
                "model": str(reader.MODEL_7B),
                "at": reader.now(),
                "questions": sum(map(len, cases.values())),
            },
        )
        write(out / "cases.json", cases)
        write(out / "gate.json", gate)
        freeze(out, design=DESIGN)


def summarize(rows):
    terms = {
        "batch_int8": {"i4": 1, "i1": -1},
        "batch_mix6": {"m4": 1, "m1": -1},
        "codec_single": {"m1": 1, "i1": -1},
        "codec_four": {"m4": 1, "i4": -1},
        "batch_avg": {"i4": 0.5, "m4": 0.5, "m1": -0.5, "i1": -0.5},
        "codec_avg": {"m1": 0.5, "m4": 0.5, "i1": -0.5, "i4": -0.5},
        "interaction": {"m4": 1, "i4": -1, "m1": -1, "i1": 1},
        "diagonal": {"m4": 1, "i1": -1},
    }
    metrics = {}
    for field in ("accuracy", "credit"):
        records = metrics[field] = {}
        for name, t in terms.items():
            diff = np.array(
                [sum(w * r["scores"][a][field] for a, w in t.items()) for r in rows]
            )
            obj = video_interval([r["key"] for r in rows], diff * 100)
            del obj["per_video_sum"]
            obj.update(
                terms=t, positive=int((diff > 0).sum()), negative=int((diff < 0).sum())
            )
            records[name] = obj
        assert (
            abs(
                records["diagonal"]["mean"]
                - records["batch_avg"]["mean"]
                - records["codec_avg"]["mean"]
            )
            < 1e-8
        )
    return metrics


def report(root):
    src = root / "gpu"
    reader.clean.verify(src)
    p = read(src / "protocol.json")
    assert (
        read(src / "report.json")["exact"] and reader.sha(src / "design.json") == DESIGN
    )
    reference = {r["uid"]: r for r in read(Path(p["source"]) / "report.json")["rows"]}
    rows = []
    calls = 0
    for j in range(3):
        part = root / f"part-{j}"
        reader.clean.verify(part)
        cases, gate, lookup = build(src, j)
        assert cases == read(part / "cases.json") and gate == read(part / "gate.json")
        assert all(
            (part / "data" / k).samefile(src / "data" / (k + ".packed")) for k in cases
        )
        folder = part / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        old = Path(p["key8"]) / part.name
        gold = read(Path(read(old / "protocol.json")["old"]) / "evaluation.json")
        for u, (k, known, choices, refs) in lookup.items():
            if u in cases.get(k, {}):
                new = read(folder / (u + ".json"))
                assert set(new) == set(cases[k][u]["selections"])
                calls += len(new)
                known.update(new)
            scores = {}
            assert k == gold[u]["video"] == reference[u]["key"]
            for a in ARMS:
                res = known[refs[a]]
                assert res["times"] == choices[a] and res["image_tokens"] == 1344
                scores[a] = evidence(res["raw"], gold[u]["answer"])
            for a, b in [("i1", "key8"), ("m4", "A")]:
                assert scores[a]["pred"] == reference[u]["pred"][b]
            rows.append({"uid": u, "key": k, "scores": scores, "from": refs})
    assert len(rows) == len({r["uid"] for r in rows}) == 1274
    metrics = summarize(rows)
    totals = {a: sum(r["scores"][a]["accuracy"] for r in rows) for a in ARMS}
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "new_calls": calls,
            "correct": totals,
            "effects_pp": metrics,
            "rows": rows,
        },
    )
    print(calls, totals, metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        report(root)
