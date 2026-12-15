"""Natural timestamp queries. The selection path takes no ground-truth interval."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.report_long_memory import compare
from script.run_capacity_curve import read, reader, work, write
from script_core.clock_query import choose, display_clock, grids, target

ENTRY = "script/run_clock_query.py"
DESIGN = "b2c144258dbe0ea52d09588d430e9852f833e717f69ae4bea91d509154aa2778"
STORE = {
    "k16": "k16",
    "clock64": "k64",
    "clock192": "k192",
    "displaced": "k192",
    "clip192": "k192",
}


def cohort(series, curve, study):
    groups = {"dev": {}, "test": {}}
    manifest = read(curve / "cohort.json")
    if (
        reader.sha(series / "lv.jsonl") != manifest["source_sha"]
        or reader.sha(study / "design.json") != DESIGN
    ):
        raise ValueError("source changed")
    for row in map(json.loads, (series / "lv.jsonl").read_text().splitlines()):
        key = row["key"]
        part = "dev" if key in manifest["excluded"] else "test"
        for q in row["qa"]:
            stem = q["question"].split("(A)")[0].strip()
            uid = str(q["uid"])
            if part == "test":
                assert uid in manifest["test"][key]
            if target(stem) is not None:
                groups[part].setdefault(key, []).append(uid)
    assert [sum(map(len, g.values())) for g in groups.values()] == [30, 178]
    dest = study / "cohort.json"
    if not dest.exists():
        write(dest, groups)
    if groups != read(dest):
        raise ValueError("cohort changed")
    return groups


def prepare(series, study, out, groups, sources, part):
    if out.exists() or reader.sha(study / "design.json") != DESIGN:
        raise ValueError("wrong plan or duplicate")
    membership = read(study / "cohort.json")[part]
    data = {}
    gold = {}
    archive = {}
    provenance = {}
    frozen = {}
    gate = None
    seen = {}
    for key, uids in groups.items():
        assert uids == membership[key] and uids
        base, direct = sources[key]
        if direct not in seen:
            assert (
                read(base / "report.json")["complete"]
                and read(direct / "report.json")["complete"]
            )
            assert read(direct / "protocol.json")["model"] == str(reader.MODEL_7B)
            seen[direct] = read(
                direct / ("queries.json" if part == "dev" else "cases.json")
            )
        hashes = read(base / "frozen_hashes.json")
        for rel in [
            "queries.json",
            "evaluation.json",
            f"states/{key}/compressed.bin",
            f"states/{key}/metadata.json",
        ]:
            assert reader.sha(base / rel) == hashes[rel]
            if rel.startswith("states/"):
                assert reader.sha(series / rel) == hashes[rel]
                frozen[rel] = hashes[rel]
        qs = read(base / "queries.json")[key]
        labels = read(base / "evaluation.json")
        state = series / "states" / key
        pool = grids(
            read(state / "metadata.json")["samples"], bank(state / "compressed.bin")
        )
        data[key] = {}
        provenance[key] = {"baseline": str(base), "direct": str(direct), "hashes": {}}
        for uid in uids:
            q = qs[uid]
            assert (
                q["query"] == q["prompt"].split("(A)")[0].strip()
                and q["prompt"] == seen[direct][key][uid]["prompt"]
            )
            choices = choose(pool, q["query"])
            prefix = read(base / "shards/s0" / f"{uid}.json")
            path = direct / "shards/s0" / f"{uid}.json"
            values = read(path)
            provenance[key]["hashes"][uid] = reader.sha(path)
            choices["clip192"] = prefix["top"]["times"]
            assert set(choices["clip192"]) <= set(pool["k192"])
            assert choices["k16"] == prefix["compressed"]["times"]
            names = ["compressed", "top"] if part == "dev" else ["k16", "k192"]
            archive[uid] = {}
            for arm, name in zip(["k16", "clip192"], names):
                assert (
                    values[name]["times"] == choices[arm]
                    and values[name]["image_tokens"] == 1344
                )
                archive[uid][arm] = values[name]
            if gate is None:
                gate = {"uid": uid, "prefix_scores": prefix["compressed"]["raw"]}
            data[key][uid] = {"prompt": q["prompt"], "selections": choices}
            assert uid not in gold and labels[uid]["video"] == key
            gold[uid] = labels[uid]
    if not gold:
        raise ValueError("empty cohort")
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    protocol = {
        "at": reader.now(),
        "part": part,
        "design_sha": DESIGN,
        "questions": len(gold),
        "videos": list(data),
        "model": str(reader.MODEL_7B),
    }
    for name, value in [
        ("protocol", protocol),
        ("cases", data),
        ("evaluation", gold),
        ("archived", archive),
        ("sources", provenance),
        ("gate", gate),
    ]:
        file = out / (name + ".json")
        write(file, value)
        frozen[file.name] = reader.sha(file)
    for folder in ["script", "script_core"]:
        for src in (ROOT / folder).rglob("*.py"):
            file = out / "runtime" / src.relative_to(ROOT)
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, file)
            frozen[str(file.relative_to(out))] = reader.sha(file)
    shutil.copyfile(study / "design.json", out / "design.json")
    frozen["design.json"] = DESIGN
    write(out / "frozen_hashes.json", frozen)


def collect(roots):
    rows = []
    videos = set()
    used = set()
    for out in roots:
        reader.clean.verify(out)
        if reader.sha(out / "design.json") != DESIGN:
            raise ValueError("design changed")
        folder = out / "shards/s0"
        gate = read(folder / "gate.json")
        assert max(gate["direct_delta"], gate["prefix_delta"]) <= 0.05
        labels = read(out / "evaluation.json")
        archive = read(out / "archived.json")
        for key, qs in read(out / "cases.json").items():
            assert key not in videos
            videos.add(key)
            state = out / "states" / key
            pool = grids(
                read(state / "metadata.json")["samples"], bank(state / "compressed.bin")
            )
            for uid, q in qs.items():
                stem = q["prompt"].split("(A)")[0].strip()
                idx = choose(pool, stem)
                idx["clip192"] = archive[uid]["clip192"]["times"]
                assert q["selections"] == idx and uid not in used
                used.add(uid)
                bounds = labels[uid]["bounds"]
                result = read(folder / f"{uid}.json")
                assert set(result) == set(STORE)
                row = {
                    "uid": uid,
                    "key": key,
                    "center": target(stem),
                    "ok": {},
                    "nearest_s": {},
                    "stored": {},
                    "shown": {},
                }
                for arm, mode in STORE.items():
                    r = result[arm]
                    ts = r["times"]
                    assert (
                        len(ts) == 16 and ts == idx[arm] and set(ts) <= set(pool[mode])
                    )
                    assert r.get("displayed_times", ts) == display_clock(q, arm)
                    assert (
                        r["image_tokens"] == 1344
                        and len(r["raw"]) == 4
                        and np.isfinite(r["raw"]).all()
                    )
                    if arm in archive[uid]:
                        assert (
                            np.max(
                                np.abs(np.subtract(r["raw"], archive[uid][arm]["raw"]))
                            )
                            <= 0.05
                        )
                    row["ok"][arm] = (
                        "ABCD"[np.argmax(r["raw"])] == labels[uid]["answer"]
                    )
                    row["nearest_s"][arm] = min(abs(t - row["center"]) for t in ts)
                    if bounds:
                        for name, sites in [("stored", pool[mode]), ("shown", ts)]:
                            row[name][arm] = any(
                                bounds[0] <= t < bounds[1] for t in sites
                            )
                rows.append(row)
    return rows


def report(roots):
    rows = collect(roots)
    plan = read(roots[0] / "design.json")
    metrics = {}
    for arm in STORE:
        v = {
            k: sum(r[k].get(arm, False) for r in rows)
            for k in ("ok", "stored", "shown")
        }
        v["median_nearest_s"] = float(np.median([r["nearest_s"][arm] for r in rows]))
        metrics[arm] = v
    return {
        "at": reader.now(),
        "questions": len(rows),
        "videos": len({r["key"] for r in rows}),
        "annotated": sum(bool(r["shown"]) for r in rows),
        "metrics": metrics,
        "comparisons": [
            compare(a, b, rows) for a, b in plan["primary"] + plan["secondary"]
        ],
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["supervise", "work"])
    p.add_argument("--gpu", choices=["0123"])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    root = args.out.resolve()
    if args.cmd == "supervise":
        if not args.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(args.gpu))
    else:
        work(root, display_clock)
