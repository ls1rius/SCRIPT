"""Direct readout at matched visual token counts with identical cached JPEG data."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.report_long_memory import compare
from script.run_capacity_curve import read, reader, work, write
from script_core.read_resolution import allocation

ENTRY = "script/run_read_resolution.py"
DESIGN = "a23fe03c300176ae10a8c3549f24e5c2c7ce34ae794f6960a817394a5bf81c3e"


def prepare(series, direct, replica, study, out):
    if out.exists() or reader.sha(study / "design.json") != DESIGN:
        raise ValueError(out)
    sources = {}
    data = {}
    gold = {}
    frozen = {}
    archive = {}
    gate = None
    for i in range(1, 5):
        batch = f"batch-{i:03d}"
        base = series / "qa" / batch
        current = direct if i <= 2 else replica
        assert (
            read(base / "report.json")["complete"]
            and read(current / "report.json")["complete"]
        )
        assert read(current / "protocol.json")["model"] == str(reader.MODEL_7B)
        hashes = read(base / "frozen_hashes.json")
        for rel in ["queries.json", "evaluation.json"]:
            assert reader.sha(base / rel) == hashes[rel]
        labels = read(base / "evaluation.json")
        prompts = read(current / "queries.json")
        for key, qs in read(base / "queries.json").items():
            assert key not in data
            rel = f"states/{key}/compressed.bin"
            digest = reader.sha(series / rel)
            assert digest == hashes[rel]
            frozen[rel] = digest
            times = bank(series / rel)
            file = base / "shards/s0" / f"{key}.retrieval.json"
            sim = read(file)
            assert list(qs) == sim["uids"] and len(qs) == len(sim["scores"])
            sources[key] = {
                "retrieval": str(file),
                "sha": reader.sha(file),
                "direct": str(current),
            }
            data[key] = {}
            for uid, values in zip(sim["uids"], sim["scores"]):
                assert uid not in gold and labels[uid]["video"] == key
                sites, sizes = allocation(key, uid, times, values)
                assert qs[uid]["prompt"] == prompts[key][uid]["prompt"]
                ref = read(current / "shards/s0" / f"{uid}.json")["top"]
                prior = read(base / "shards/s0" / f"{uid}.json")["top"]
                assert (
                    ref["times"] == sites["high16"] == prior["times"]
                    and ref["image_tokens"] == 1344
                )
                if not gate:
                    gate = {"uid": uid, "prefix_scores": prior["raw"]}
                archive[uid] = {"high16": ref}
                data[key][uid] = {
                    "prompt": qs[uid]["prompt"],
                    "selections": sites,
                    "sizes": sizes,
                }
                gold[uid] = labels[uid]
    assert len(data) == 20 and len(gold) == 275
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    protocol = {
        "at": reader.now(),
        "model": str(reader.MODEL_7B),
        "questions": len(gold),
        "videos": list(data),
        "design_sha": DESIGN,
    }
    for name, x in [
        ("sources", sources),
        ("protocol", protocol),
        ("cases", data),
        ("evaluation", gold),
        ("gate", gate),
        ("archived", archive),
    ]:
        dest = out / (name + ".json")
        write(dest, x)
        frozen[dest.name] = reader.sha(dest)
    shutil.copyfile(study / "design.json", out / "design.json")
    frozen["design.json"] = DESIGN
    for folder in ["script", "script_core"]:
        for p in (ROOT / folder).rglob("*.py"):
            dest = out / "runtime" / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            frozen[str(dest.relative_to(out))] = reader.sha(dest)
    write(out / "frozen_hashes.json", frozen)


def collect(out, with_predictions):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    gold = read(out / "evaluation.json")
    sources = read(out / "sources.json")
    rows = []
    for key, qs in read(out / "cases.json").items():
        src = sources[key]
        p = Path(src["retrieval"])
        assert reader.sha(p) == src["sha"]
        sim = read(p)
        assert sim["uids"] == list(qs)
        times = bank(out / "states" / key / "compressed.bin")
        for uid, values in zip(sim["uids"], sim["scores"]):
            sites, sizes = allocation(key, uid, times, values)
            assert sites == qs[uid]["selections"] and sizes == qs[uid]["sizes"]
            bounds = gold[uid]["bounds"]
            row = {
                "key": key,
                "uid": uid,
                "bounds": bounds,
                "hit": {},
                "ok": {},
                "tokens": {},
            }
            if bounds:
                row["hit"] = {
                    arm: any(bounds[0] <= s < bounds[1] for s in ts)
                    for arm, ts in sites.items()
                }
            if with_predictions:
                results = read(out / "shards/s0" / f"{uid}.json")
                assert set(results) == set(sites)
                baseline = read(Path(src["direct"]) / "shards/s0" / f"{uid}.json")[
                    "top"
                ]
                np.testing.assert_allclose(
                    baseline["raw"], results["high16"]["raw"], rtol=0, atol=0.05
                )
                for arm, r in results.items():
                    assert sites[arm] == r["times"] and r["image_tokens"] == 1344
                    assert len(r["raw"]) == 4 and np.isfinite(r["raw"]).all()
                    row["ok"][arm] = "ABCD"[np.argmax(r["raw"])] == gold[uid]["answer"]
                    row["tokens"][arm] = r["tokens"]
            rows.append(row)
    assert len(rows) == len({r["uid"] for r in rows}) == 275
    return rows


def report(out, with_predictions=True):
    rows = collect(out, with_predictions)
    design = read(out / "design.json")
    short = [r for r in rows if r["bounds"] and r["bounds"][1] - r["bounds"][0] <= 60]

    def summary(data):
        metrics = {}
        for name in ["high16", "mixed32", "random32", "low48"]:
            metrics[name] = {"hit": sum(r["hit"].get(name, False) for r in data)}
            if with_predictions and data:
                metrics[name].update(
                    correct=sum(r["ok"][name] for r in data),
                    mean_tokens=float(np.mean([r["tokens"][name] for r in data])),
                )
        return {
            "n": len(data),
            "annotated": sum(bool(r["bounds"]) for r in data),
            "metrics": metrics,
            "comparisons": [
                compare(a, b, data) for a, b in design["primary"] + design["secondary"]
            ]
            if with_predictions
            else [],
        }

    result = {
        "at": reader.now(),
        "complete": with_predictions,
        "all": summary(rows),
        "short": summary(short),
        "rows": rows,
    }
    if with_predictions:
        result["supports_replication"] = all(
            c["net"] > 0 and c["video_bootstrap_95pp"][0] > 0
            for c in result["all"]["comparisons"][:2]
        )
        result["short_already_shown"] = summary(
            [r for r in short if r["hit"]["high16"]]
        )
        result["short_newly_shown"] = summary(
            [r for r in short if not r["hit"]["high16"] and r["hit"]["mixed32"]]
        )
    write(out / ("report.json" if with_predictions else "selection.json"), result)
    print(result["short"]["metrics"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    for name in ["out", "series", "direct", "replica", "study"]:
        p.add_argument("--" + name, type=Path, required=name == "out")
    p.add_argument("--gpu", choices=["0123"])
    args = p.parse_args()
    root = args.out.resolve()
    if args.cmd == "prepare":
        prepare(
            args.series.resolve(),
            args.direct.resolve(),
            args.replica.resolve(),
            args.study.resolve(),
            root,
        )
        report(root, False)
    elif args.cmd == "supervise":
        if not args.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(args.gpu))
    elif args.cmd == "work":
        work(root, multires=True)
    else:
        report(root)
