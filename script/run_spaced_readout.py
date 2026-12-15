"""Frozen practical diversity probe and its position-permuted control."""

import argparse
import itertools
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.audit_readout_gains import distance
from script.report_long_memory import compare
from script.run_capacity_curve import read, reader, work, write
from script_core.long_memory import choose
from script_core.spaced_readout import permutation, suppress

ENTRY = "script/run_spaced_readout.py"
DESIGN = "ccff85a8e12e0a87e8235f0fff738aa6dc74e5bea1d2c92e86165aa91fad52e7"
ARMS = ["high16", "strat", "spaced", "placebo"]


def build(src):
    reader.clean.verify(src)
    assert read(src / "report.json")["complete"]
    data = read(src / "cases.json")
    labels = read(src / "evaluation.json")
    sources = read(src / "sources.json")
    cached = {}
    checks = {}
    for key, qs in data.items():
        times = bank(src / "states" / key / "compressed.bin")
        f = Path(sources[key]["retrieval"])
        assert reader.sha(f) == sources[key]["sha"]
        values = read(f)
        assert values["uids"] == list(qs) and len(qs) == len(values["scores"])
        shuffled = permutation(key)
        for uid, v in zip(values["uids"], values["scores"]):
            ref = choose(v, times)
            idx = {
                "high16": ref["top"],
                "strat": ref["strat"],
                "spaced": suppress(v, range(192)),
                "placebo": suppress(v, shuffled),
            }
            ranks = sorted(range(192), key=lambda i: (-v[i], i))
            stamps = {k: [times[j] for j in s] for k, s in idx.items()}
            checks[uid] = {
                k: {
                    "mean_rank": float(np.mean([1 + ranks.index(j) for j in s])),
                    "adjacent": sum(b - a <= 2 for a, b in itertools.pairwise(s)),
                }
                for k, s in idx.items()
            }
            result = read(Path(sources[key]["direct"]) / "shards/s0" / f"{uid}.json")
            cached[uid] = {"high16": result["top"], "strat": result["strat"]}
            for k, item in cached[uid].items():
                assert item["times"] == stamps[k] and item["image_tokens"] == 1344
            assert stamps["high16"] == qs[uid]["selections"]["high16"]
            qs[uid] = {
                "prompt": qs[uid]["prompt"],
                "selections": stamps,
                "sizes": {k: [84] * 16 for k in ARMS},
            }
    assert len(cached) == len(labels) == 275
    return {
        "cases": data,
        "archived": cached,
        "evaluation": labels,
        "checks": checks,
        "gate": read(src / "gate.json"),
    }


def prepare(src, out):
    if out.exists() or reader.sha(out.parent / "design.json") != DESIGN:
        raise ValueError(out)
    obj = build(src)
    out.mkdir(parents=True)
    (out / "states").symlink_to(src / "states", target_is_directory=True)
    for n, v in obj.items():
        write(out / (n + ".json"), v)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "model": str(reader.MODEL_7B),
            "questions": 275,
            "videos": list(obj["cases"]),
            "design_sha": DESIGN,
            "source": str(src),
        },
    )
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for d in ["script", "script_core"]:
        for file in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / file.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    files = (
        list(out.glob("*.json"))
        + list((out / "runtime").rglob("*.py"))
        + [out / "states" / k / "compressed.bin" for k in obj["cases"]]
    )
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def report(out, scored):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    design = read(out / "design.json")
    obj = build(Path(read(out / "protocol.json")["source"]))
    for name, x in obj.items():
        assert read(out / (name + ".json")) == x
    rows = []
    for key, qs in obj["cases"].items():
        for uid, q in qs.items():
            y = obj["evaluation"][uid]
            bounds = y["bounds"]
            row = {"uid": uid, "key": key, "checks": obj["checks"][uid], "ok": {}}
            if bounds and bounds[1] - bounds[0] <= 60:
                row["distance"] = {
                    k: distance(ts, bounds) for k, ts in q["selections"].items()
                }
            if scored:
                v = read(out / "shards/s0" / f"{uid}.json")
                assert list(v) == ARMS
                for k, r in v.items():
                    assert (
                        r["times"] == q["selections"][k] and r["image_tokens"] == 1344
                    )
                    assert len(r["raw"]) == 4 and np.isfinite(r["raw"]).all()
                    if k in obj["archived"][uid]:
                        old = obj["archived"][uid][k]
                        np.testing.assert_allclose(
                            r["raw"], old["raw"], atol=0.05, rtol=0
                        )
                        assert np.argmax(r["raw"]) == np.argmax(old["raw"])
                    row["ok"][k] = "ABCD"[np.argmax(r["raw"])] == y["answer"]
            rows.append(row)
    short = [r for r in rows if "distance" in r]
    assert len(short) == 181
    metrics = {
        k: {
            "mean_rank": float(np.mean([r["checks"][k]["mean_rank"] for r in rows])),
            "adjacent": float(np.mean([r["checks"][k]["adjacent"] for r in rows])),
            "hits": [sum(r["distance"][k] <= t for r in short) for t in [0, 30, 90]],
        }
        for k in ARMS
    }
    assert (
        metrics["spaced"]["hits"] == [40, 109, 159]
        and metrics["spaced"]["adjacent"] == 0
    )
    result = {"at": reader.now(), "complete": scored, "metrics": metrics, "rows": rows}
    if scored:
        for k in ARMS:
            metrics[k].update(
                correct=sum(r["ok"][k] for r in rows),
                short=sum(r["ok"][k] for r in short),
            )
        comps = [
            compare(a, b, rows) for a, b in design["primary"] + design["secondary"]
        ]
        result.update(
            comparisons=comps,
            supports_replication=all(
                c["video_bootstrap_95pp"][0] > 0 and c["net"] > 0 for c in comps[:2]
            ),
        )
    write(out / ("report.json" if scored else "selection.json"), result)
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.source.resolve(), root)
        report(root, False)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        reader.clean.verify(root)
        work(root, multires=True)
    else:
        report(root, True)
