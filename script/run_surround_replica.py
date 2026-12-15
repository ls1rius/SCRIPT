"""Single frozen 900-question LVBench test. No interim outcome analysis."""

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
from script_core.long_memory import interval
from script_core.surround import adjusted, clock, surround

ENTRY = "script/run_surround_replica.py"
DESIGN = "79508ad49a4c171546378e19894bab1a5cd933078b92802e1f73ba8c59d07d1b"
POLICY = "18ce7915a6f9573a862703394201ef00ab02ed38791db64ae0665a2b11628499"
ARMS = ("near", "context", "matched", "far", "far_true", "gap120")


def extra(t, bounds):
    lo, hi = bounds
    candidates = [x for x in t if not lo - 120 <= x < hi + 120]
    if len(candidates) < 16:
        raise ValueError("not enough candidates for gap control")
    return sorted(sorted(candidates, key=lambda x: (abs(x - (lo + hi) / 2), x))[:16])


def inputs(series, curve):
    spec = read(curve / "cohort.json")
    if (
        reader.sha(series / "lv.jsonl") != spec["source_sha"]
        or reader.sha(ROOT / "script_core/surround.py") != POLICY
    ):
        raise ValueError("metadata or selection changed")
    assert read(series / "packing.json")["missing"] == []
    c = spec["test"]
    assert len(c) == 83 and not set(c) & set(spec["excluded"])
    records = {
        r["key"]: r["qa"]
        for r in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    prior = curve / "test/batch-005"
    base = series / "qa/batch-005"
    assert all(read(d / "report.json")["complete"] for d in [prior, base])
    prepared = read(prior / "cases.json")
    data, labels, archive = {}, {}, {}
    gate = None
    for key in sorted(c, key=lambda k: (k not in prepared, k)):
        state = series / "states" / key
        m = read(state / "metadata.json")
        assert (
            m["key"] == key
            and reader.sha(state / "compressed.bin") == m["hashes"]["compressed.bin"]
        )
        t = bank(state / "compressed.bin")
        assert sorted(str(q["uid"]) for q in records[key]) == sorted(c[key])
        for q in records[key]:
            uid = str(q["uid"])
            bounds = interval(q["time_reference"])
            if (
                not bounds
                or not (0 <= bounds[0] < bounds[1] <= m["samples"])
                or bounds[1] - bounds[0] > 60
            ):
                continue
            panels, h = surround(t, bounds)
            panels["gap120"] = extra(t, bounds)
            assert tuple(panels) == ARMS and uid not in labels
            if not gate:
                assert key in prepared and q["question"] == prepared[key][uid]["prompt"]
                first = read(base / "shards/s0" / f"{uid}.json")["compressed"]
                direct = read(prior / "shards/s0" / f"{uid}.json")["k16"]
                assert (
                    first["times"]
                    == direct["times"]
                    == prepared[key][uid]["selections"]["k16"]
                )
                assert set(first["times"]) <= set(t)
                gate = {"uid": uid, "prefix_scores": first["raw"]}
                archive[uid] = {"k16": direct}
                panels = {"k16": direct["times"], **panels}
            labels[uid] = {"key": key, "bounds": list(bounds), "answer": q["answer"]}
            data.setdefault(key, {})[uid] = {
                "prompt": q["question"],
                "h": h,
                "selections": panels,
            }
    assert (
        set(data) == set(c)
        and len(labels) == 900
        and sum(q["h"] > 0 for qs in data.values() for q in qs.values()) == 464
    )
    return {"cases": data, "evaluation": labels, "gate": gate, "archived": archive}


def prepare(series, curve, out):
    if out.exists() or reader.sha(out.parent / "design.json") != DESIGN:
        raise ValueError("root or plan")
    objects = inputs(series, curve)
    out.mkdir(parents=True)
    (out / "states").symlink_to(series / "states", target_is_directory=True)
    for name, x in objects.items():
        write(out / (name + ".json"), x)
    plan = {
        "at": reader.now(),
        "design_sha": DESIGN,
        "policy_sha": POLICY,
        "questions": 900,
        "videos": list(objects["cases"]),
        "series": str(series),
        "curve": str(curve),
        "cohort_sha": reader.sha(curve / "cohort.json"),
        "model": str(reader.MODEL_7B),
    }
    write(out / "protocol.json", plan)
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for directory in ("script", "script_core"):
        for f in (ROOT / directory).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = (
        list(out.glob("*.json"))
        + list((out / "runtime").rglob("*.py"))
        + [
            out / "states" / k / name
            for k in objects["cases"]
            for name in ["compressed.bin", "metadata.json"]
        ]
    )
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def report(out):
    reader.clean.verify(out)
    protocol = read(out / "protocol.json")
    curve = Path(protocol["curve"])
    assert read(out / "control/queue_status.json")["state"] == "complete"
    assert (
        reader.sha(out / "design.json") == DESIGN
        and reader.sha(curve / "cohort.json") == protocol["cohort_sha"]
    )
    design = read(out / "design.json")
    objects = inputs(Path(protocol["series"]), curve)
    for name, x in objects.items():
        assert read(out / (name + ".json")) == x
    rows = []
    for key, qs in objects["cases"].items():
        for uid, q in qs.items():
            s = read(out / "shards/s0" / f"{uid}.json")
            assert list(s) == list(q["selections"])
            for k, v in s.items():
                assert v["times"] == q["selections"][k] and v["image_tokens"] == 1344
                assert v.get("displayed_times", v["times"]) == clock(q, k)
                assert len(v["raw"]) == 4 and np.isfinite(v["raw"]).all()
                if k == "k16":
                    np.testing.assert_allclose(
                        v["raw"], objects["archived"][uid][k]["raw"], atol=0.05, rtol=0
                    )
            if not q["h"]:
                assert s["context"]["raw"] == s["matched"]["raw"] == s["near"]["raw"]
            assert s["context"]["tokens"] == s["far"]["tokens"]
            pred = {k: "ABCD"[np.argmax(s[k]["raw"])] for k in ARMS}
            rows.append(
                {
                    "key": key,
                    "uid": uid,
                    "h": q["h"],
                    "pred": pred,
                    "ok": {
                        k: p == objects["evaluation"][uid]["answer"]
                        for k, p in pred.items()
                    },
                    "gap_overlap": len(
                        set(s["context"]["times"]) & set(s["gap120"]["times"])
                    ),
                }
            )
    stored = [r for r in rows if r["h"]]
    assert len(rows) == 900 and len(stored) == 464
    primary = []
    for (a, b), z in zip(design["primary"], [rows, stored]):
        c = compare(a, b, z)
        ci = adjusted(z, a, b)
        c.update(adjusted_975pp=ci, supported=c["net"] > 0 and ci[0] > 0)
        primary.append(c)

    def summarize(z):
        return {
            "n": len(z),
            "correct": {k: sum(r["ok"][k] for r in z) for k in ARMS},
            "mean_gap_overlap": float(np.mean([r["gap_overlap"] for r in z])),
            "effects": [
                compare(a, b, z) for a, b in design["primary"] + design["secondary"]
            ],
        }

    write(
        out / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "primary": primary,
            "all": summarize(rows),
            "stored": summarize(stored),
            "absent": summarize([r for r in rows if not r["h"]]),
            "rows": rows,
        },
    )
    print(primary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--series", type=Path)
    p.add_argument("--curve", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.series.resolve(), a.curve.resolve(), root)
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
        work(root, display_clock=clock)
    else:
        report(root)
