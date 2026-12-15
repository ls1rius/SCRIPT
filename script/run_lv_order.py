"""Transfer the untimed fixed-endpoints test to real LVBench memory readout."""

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.report_long_memory import compare
from script.run_capacity_curve import read, reader, work, write
from script_core.clock_query import target

DESIGN = "a4747c85d3b5e0e36deea01e1b14da097efcdd6378c583b103a72fbcfc4e6d9f"
ENTRY = "script/run_lv_order.py"


def orders(times, values):
    if (
        len(values) != len(times)
        or len(times) != 192
        or times != sorted(set(times))
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid retrieval")
    ranked = [
        times[j] for j in sorted(range(len(times)), key=lambda j: (-values[j], j))[:16]
    ]
    a = sorted(ranked)
    return {
        "natural": a,
        "middle_rev": a[:1] + a[-2:0:-1] + a[-1:],
        "reverse": a[::-1],
        "ranked": ranked,
    }


def build(source):
    sources = read(source / "sources.json")
    data = read(source / "cases.json")
    for key, qs in data.items():
        path = Path(sources[key]["retrieval"])
        assert reader.sha(path) == sources[key]["sha"]
        sim = read(path)
        times = bank(source / "states" / key / "compressed.bin")
        assert list(qs) == sim["uids"] and len(qs) == len(sim["scores"])
        for q, values in zip(qs.values(), sim["scores"]):
            presentation = orders(times, values)
            selected = presentation["natural"]
            assert (
                selected == q["selections"]["high16"]
                and q["sizes"]["high16"] == [84] * 16
            )
            q["selections"] = {k: selected for k in ["high16", *presentation]}
            q["presentation"] = presentation
            del q["sizes"]
    return data


def prepare(source, out):
    design = out.parent / "design.json"
    if (
        out.exists()
        or reader.sha(design) != DESIGN
        or not read(source / "report.json")["complete"]
    ):
        raise ValueError("invalid inputs")
    reader.clean.verify(source)
    data = build(source)
    assert len(data) == 20 and sum(map(len, data.values())) == 275
    out.mkdir(parents=True)
    (out / "states").symlink_to(source / "states", target_is_directory=True)
    plan = {
        "at": reader.now(),
        "source": str(source),
        "design_sha": DESIGN,
        "model": str(reader.MODEL_7B),
        "questions": 275,
        "videos": list(data),
    }
    write(out / "protocol.json", plan)
    write(out / "cases.json", data)
    shutil.copyfile(design, out / "design.json")
    for name in ["gate.json", "archived.json", "evaluation.json", "sources.json"]:
        shutil.copyfile(source / name, out / name)
    for d in ["script", "script_core"]:
        for file in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / file.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    files = (
        list(out.glob("*.json"))
        + list((out / "runtime").rglob("*.py"))
        + [out / "states" / k / "compressed.bin" for k in data]
    )
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def report(out):
    reader.clean.verify(out)
    plan = read(out / "protocol.json")
    source = Path(plan["source"])
    reader.clean.verify(source)
    assert reader.sha(out / "design.json") == DESIGN
    design = read(out / "design.json")
    data = build(source)
    assert data == read(out / "cases.json")
    gold = read(out / "evaluation.json")
    archived = read(out / "archived.json")
    pattern = re.compile(design["temporal_pattern"], re.IGNORECASE)
    rows = []
    for key, qs in data.items():
        times = bank(out / "states" / key / "compressed.bin")
        for uid, q in qs.items():
            s = read(out / "shards/s0" / f"{uid}.json")
            assert list(s) == list(q["selections"])
            a = archived[uid]["high16"]
            np.testing.assert_allclose(a["raw"], s["high16"]["raw"], rtol=0, atol=0.05)
            assert np.argmax(a["raw"]) == np.argmax(s["high16"]["raw"])
            pred = {}
            for arm, v in s.items():
                assert v["times"] == q["selections"][arm] and v["image_tokens"] == 1344
                assert len(v["raw"]) == 4 and np.isfinite(v["raw"]).all()
                if arm != "high16":
                    assert v["untimed"] and v["presentation"] == q["presentation"][arm]
                    assert v["tokens"] == s["natural"]["tokens"] < s["high16"]["tokens"]
                pred[arm] = "ABCD"[np.argmax(v["raw"])]
            stem = q["prompt"].split("(A)")[0].strip()
            bounds = gold[uid]["bounds"]
            stage = "other"
            if bounds and bounds[1] - bounds[0] <= 60:
                stage = "absent"
                if any(bounds[0] <= t < bounds[1] for t in times):
                    stage = "stored"
                if any(bounds[0] <= t < bounds[1] for t in a["times"]):
                    stage = "shown"
            rows.append(
                {
                    "key": key,
                    "uid": uid,
                    "pred": pred,
                    "ok": {k: p == gold[uid]["answer"] for k, p in pred.items()},
                    "temporal": bool(pattern.search(stem)),
                    "clock": target(stem) is not None,
                    "types": gold[uid]["types"],
                    "stage": stage,
                }
            )
    assert len(rows) == len({r["uid"] for r in rows}) == 275

    def summary(z):
        comps = []
        for a, b in design["primary"] + design["secondary"]:
            c = compare(a, b, z)
            c["changed"] = sum(r["pred"][a] != r["pred"][b] for r in z)
            comps.append(c)
        return {
            "n": len(z),
            "correct": {k: sum(r["ok"][k] for r in z) for k in rows[0]["ok"]},
            "comparisons": comps,
        }

    result = {"at": reader.now(), "complete": True, "all": summary(rows), "rows": rows}
    for field in ["temporal", "clock", "stage"]:
        result[field] = {
            str(x): summary([r for r in rows if r[field] == x])
            for x in sorted({r[field] for r in rows})
        }
    result["types"] = {
        t: summary([r for r in rows if t in r["types"]])
        for t in sorted({t for r in rows for t in r["types"]})
    }
    main = result["all"]["comparisons"][0]
    result["supports_replication"] = (
        main["net"] > 0 and main["video_bootstrap_95pp"][0] > 0
    )
    write(out / "report.json", result)
    print(result["all"])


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
        work(root, order_mode=True)
    else:
        report(root)
