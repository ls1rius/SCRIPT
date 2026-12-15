"""Development only. Contrast inserting one stored reference with a matched distractor."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.audit_rank_dilution import transition
from script.audit_video_pairs import check
from script.report_long_memory import compare
from script.run_capacity_curve import read, reader, work, write
from script_core.reference_probe import clock, selections

ENTRY = "script/run_reference_probe.py"
DESIGN = "4b63b9c27db833455257881b84dbe371233fd9a6d4b01ad405ddf122a96a87d1"


def prepare(series, curve, direct, replica, study, out):
    if out.exists() or reader.sha(study / "design.json") != DESIGN:
        raise ValueError("existing experiment or changed plan")
    archive = {}
    data = {}
    gold = {}
    sources = {}
    hashes = {}
    gate = None
    for j in range(1, 5):
        base = series / "qa" / f"batch-{j:03d}"
        prior = direct if j <= 2 else replica
        assert all(
            read(d / "report.json")["complete"] for d in [base, curve / "dev", prior]
        )
        frozen = read(base / "frozen_hashes.json")
        answer = read(base / "evaluation.json")
        prompts = read(prior / "queries.json")
        for name in ["queries.json", "evaluation.json"]:
            assert reader.sha(base / name) == frozen[name]
        for key, qs in read(base / "queries.json").items():
            assert key not in sources
            for name in ["metadata.json", "compressed.bin"]:
                rel = f"states/{key}/{name}"
                assert reader.sha(series / rel) == frozen[rel]
                hashes[rel] = frozen[rel]
            state = series / "states" / key
            times = bank(state / "compressed.bin")
            n = read(state / "metadata.json")["samples"]
            clip_path = base / "shards/s0" / f"{key}.retrieval.json"
            sim = read(clip_path)
            assert list(qs) == sim["uids"] and len(qs) == len(sim["scores"])
            sources[key] = {
                "clip_path": str(clip_path),
                "clip_sha": reader.sha(clip_path),
                "readout": str(prior),
                "previous64": str(curve / "dev") if j <= 2 else None,
            }
            for uid, scores in zip(sim["uids"], sim["scores"]):
                bounds = answer[uid]["bounds"]
                if not bounds or bounds[1] - bounds[0] > 60:
                    continue
                sites, info = selections(n, times, scores, bounds)
                assert (
                    uid not in archive
                    and qs[uid]["prompt"] == prompts[key][uid]["prompt"]
                )
                pred = read(prior / "shards/s0" / f"{uid}.json")
                reused = {"k16": pred["compressed"], "k192": pred["top"]}
                if j <= 2:
                    reused["k64"] = read(curve / "dev/shards/s0" / f"{uid}.json")["k64"]
                for a, v in reused.items():
                    assert v["times"] == sites[a] and v["image_tokens"] == 1344
                if gate is None:
                    prefix = read(base / "shards/s0" / f"{uid}.json")["compressed"]
                    assert prefix["times"] == sites["k16"]
                    gate = {"uid": uid, "prefix_scores": prefix["raw"]}
                archive[uid] = reused
                data.setdefault(key, {})[uid] = {
                    "prompt": qs[uid]["prompt"],
                    "selections": sites,
                    "info": info,
                }
                gold[uid] = answer[uid]
    all_q = [q for qs in data.values() for q in qs.values()]
    assert (
        len(all_q) == len(gold) == 181
        and sum("restored" in q["selections"] for q in all_q) == 59
    )
    assert (
        sum("restored" in q["selections"] and q["info"]["read_old"] for q in all_q)
        == 12
    )
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    plan = {
        "at": reader.now(),
        "design_sha": DESIGN,
        "model": str(reader.MODEL_7B),
        "questions": len(gold),
        "videos": list(data),
        "fixed_clock": sum("fixed_clock" in q["selections"] for q in all_q),
        "cached64": sum("k64" in v for v in archive.values()),
    }
    for name, x in [
        ("gate", gate),
        ("sources", sources),
        ("protocol", plan),
        ("evaluation", gold),
        ("cases", data),
        ("archived", archive),
    ]:
        dest = out / (name + ".json")
        write(dest, x)
        hashes[dest.name] = reader.sha(dest)
    shutil.copyfile(study / "design.json", out / "design.json")
    hashes["design.json"] = DESIGN
    for directory in ["script", "script_core"]:
        for src in (ROOT / directory).rglob("*.py"):
            dest = out / "runtime" / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            hashes[str(dest.relative_to(out))] = reader.sha(dest)
    write(out / "frozen_hashes.json", hashes)
    print("prepared", plan["questions"], plan["fixed_clock"], plan["cached64"])


def collect(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    labels = read(out / "evaluation.json")
    sources = read(out / "sources.json")
    cache = read(out / "archived.json")
    rows = []
    for key, qs in read(out / "cases.json").items():
        src = sources[key]
        p = Path(src["clip_path"])
        assert reader.sha(p) == src["clip_sha"]
        sim = read(p)
        scores = dict(zip(sim["uids"], sim["scores"]))
        n = read(out / "states" / key / "metadata.json")["samples"]
        times = bank(out / "states" / key / "compressed.bin")
        for uid, q in qs.items():
            bounds = labels[uid]["bounds"]
            sites, info = selections(n, times, scores[uid], bounds)
            assert sites == q["selections"] and info == q["info"]
            res = read(out / "shards/s0" / f"{uid}.json")
            assert res.keys() == sites.keys()
            ok = {}
            for arm, v in res.items():
                assert v["times"] == sites[arm] and v.get(
                    "displayed_times", v["times"]
                ) == clock(q, arm)
                assert (
                    v["image_tokens"] == 1344
                    and len(v["raw"]) == 4
                    and np.isfinite(v["raw"]).all()
                )
                if arm in cache[uid]:
                    np.testing.assert_allclose(
                        v["raw"], cache[uid][arm]["raw"], rtol=0, atol=0.05
                    )
                ok[arm] = "ABCD"[np.argmax(v["raw"])] == labels[uid]["answer"]
            if "restored" in sites:
                assert (
                    len(
                        set(sites["restored"])
                        & set(sites["control"])
                        & set(sites["k192"])
                    )
                    == 15
                )
                if "fixed_clock" in sites:
                    assert (
                        sum(
                            i != j
                            for i, j in zip(sites["fixed_clock"], sites["restored"])
                        )
                        == 1
                    )

            def rank_state(size, info=info):
                return (
                    1
                    if info["read_" + size]
                    else 17
                    if info["stored_" + size]
                    else None
                )

            category = transition(rank_state("old"), rank_state("large"), 16)
            rows.append(
                {"uid": uid, "key": key, "ok": ok, "category": category, "info": info}
            )
    assert len(rows) == len({r["uid"] for r in rows}) == 181
    return rows


def report(out):
    rows = collect(out)
    subset = [r for r in rows if "restored" in r["ok"]]
    assert len(subset) == 59
    pairs = [
        ("restored", "control"),
        ("restored", "k192"),
        ("restored", "fixed_clock"),
        ("k192", "k64"),
    ]
    comparisons = [compare(a, b, rows) for a, b in pairs]
    counts = {
        arm: {
            "n": sum(arm in r["ok"] for r in rows),
            "correct": sum(r["ok"].get(arm, False) for r in rows),
        }
        for arm in ["restored", "control", "fixed_clock", "k16", "k64", "k192"]
    }
    result = {
        "at": reader.now(),
        "complete": True,
        "counts": counts,
        "comparisons": comparisons,
        "sign_flip": check(rows, "restored", "control"),
        "median_score_gap": float(np.median([r["info"]["score_gap"] for r in subset])),
        "median_control_distance": float(
            np.median([r["info"]["control_distance"] for r in subset])
        ),
        "supports_replication": comparisons[0]["video_bootstrap_95pp"][0] > 0
        and comparisons[1]["net"] > 0,
        "groups": {
            cat: compare("k192", "k64", [r for r in rows if r["category"] == cat])
            for cat in sorted({r["category"] for r in rows})
        },
        "rows": rows,
    }
    write(out / "report.json", result)
    print(result["comparisons"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    for name in ["series", "curve", "direct", "replica", "study", "out"]:
        p.add_argument("--" + name, type=Path, required=name == "out")
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(
            a.series.resolve(),
            a.curve.resolve(),
            a.direct.resolve(),
            a.replica.resolve(),
            a.study.resolve(),
            root,
        )
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root, clock)
    else:
        report(root)
