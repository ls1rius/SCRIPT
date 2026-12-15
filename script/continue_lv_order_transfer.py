"""Launch frozen order interventions as direct-score batches finish. One final report."""

import argparse
import fcntl
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_long_memory import compare
from script.run_lv_order import ENTRY, bank, orders, read, reader, write
from script_core.clock_query import target

DESIGN = "e0567735657a630ec900323420535dcd36ea89844f8f2c62f018b08398d696cf"
ARMS = ["high16", "natural", "middle_rev"]


def inputs(series, curve, batches):
    labels = {}
    data = {}
    archive = {}
    gate = None
    for batch in batches:
        base = series / "qa" / batch
        src = curve / "test" / batch
        reader.clean.verify(src)
        plan = read(src / "protocol.json")
        assert (
            plan["model"] == str(reader.MODEL_7B)
            and plan["batches"] == [batch]
            and not plan["reuse"]
        )
        assert read(src / "report.json")["complete"]
        gold = read(src / "evaluation.json")
        for key, qs in read(src / "cases.json").items():
            assert key not in data
            data[key] = {}
            times = bank(src / "states" / key / "compressed.bin")
            sim = read(base / "shards/s0" / f"{key}.retrieval.json")
            assert sim["uids"] == list(qs) and len(qs) == len(sim["scores"])
            for (uid, q), v in zip(qs.items(), sim["scores"]):
                chosen = q["selections"]["k192"]
                collection = orders(times, v)
                presentation = {k: collection[k] for k in ARMS[1:]}
                prior = read(src / "shards/s0" / f"{uid}.json")["k192"]
                assert (
                    prior["times"] == presentation["natural"] == chosen
                    and prior["image_tokens"] == 1344
                )
                assert uid not in labels and gold[uid]["video"] == key
                if not gate:
                    prefix = read(base / "shards/s0" / f"{uid}.json")["top"]
                    assert prefix["times"] == chosen
                    gate = {"uid": uid, "prefix_scores": prefix["raw"]}
                labels[uid] = gold[uid]
                archive[uid] = {"high16": prior}
                data[key][uid] = {
                    "prompt": q["prompt"],
                    "selections": {k: chosen for k in ARMS},
                    "presentation": presentation,
                }
    return {"cases": data, "evaluation": labels, "archived": archive, "gate": gate}


def prepare(series, curve, study, d, batches):
    obj = inputs(series, curve, batches)
    d.mkdir(parents=True)
    (d / "states").symlink_to(series / "states", target_is_directory=True)
    for name, x in obj.items():
        write(d / (name + ".json"), x)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "model": str(reader.MODEL_7B),
            "design_sha": DESIGN,
            "batches": batches,
            "questions": len(obj["evaluation"]),
            "videos": list(obj["cases"]),
            "series": str(series),
            "curve": str(curve),
        },
    )
    shutil.copyfile(study / "design.json", d / "design.json")
    for directory in ["script", "script_core"]:
        for f in (ROOT / directory).rglob("*.py"):
            dest = d / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = (
        list(d.glob("*.json"))
        + list((d / "runtime").rglob("*.py"))
        + [d / "states" / k / "compressed.bin" for k in obj["cases"]]
    )
    write(
        d / "frozen_hashes.json", {str(f.relative_to(d)): reader.sha(f) for f in files}
    )


def collect(d, pattern):
    reader.clean.verify(d)
    plan = read(d / "protocol.json")
    assert (
        reader.sha(d / "design.json") == DESIGN
        and read(d / "control/queue_status.json")["state"] == "complete"
    )
    obj = inputs(Path(plan["series"]), Path(plan["curve"]), plan["batches"])
    for name, x in obj.items():
        assert read(d / (name + ".json")) == x
    rows = []
    for key, qs in obj["cases"].items():
        times = bank(d / "states" / key / "compressed.bin")
        for uid, q in qs.items():
            output = read(d / "shards/s0" / f"{uid}.json")
            assert list(output) == ARMS
            pred = {}
            for arm, x in output.items():
                assert x["image_tokens"] == 1344 and x["times"] == q["selections"][arm]
                assert len(x["raw"]) == 4 and np.isfinite(x["raw"]).all()
                if arm == "high16":
                    old = obj["archived"][uid][arm]
                    np.testing.assert_allclose(x["raw"], old["raw"], atol=0.05, rtol=0)
                    assert np.argmax(old["raw"]) == np.argmax(x["raw"])
                else:
                    assert x["untimed"] and x["presentation"] == q["presentation"][arm]
                    assert (
                        x["tokens"]
                        == output["natural"]["tokens"]
                        < output["high16"]["tokens"]
                    )
                pred[arm] = "ABCD"[np.argmax(x["raw"])]
            gold = obj["evaluation"][uid]
            stem = q["prompt"].split("(A)")[0].strip()
            bounds = gold["bounds"]
            stage = "other"
            if bounds and bounds[1] - bounds[0] <= 60:
                stage = "absent"
                if any(bounds[0] <= t < bounds[1] for t in times):
                    stage = "stored"
                if any(bounds[0] <= t < bounds[1] for t in q["selections"]["high16"]):
                    stage = "shown"
            rows.append(
                {
                    "key": key,
                    "uid": uid,
                    "pred": pred,
                    "ok": {k: v == gold["answer"] for k, v in pred.items()},
                    "stage": stage,
                    "clock": target(stem) is not None,
                    "temporal": bool(pattern.search(stem)),
                    "types": gold["types"],
                }
            )
    return rows


def report(study, roots):
    pattern = re.compile(
        read(study / "development_design.json")["temporal_pattern"], re.IGNORECASE
    )
    rows = [r for root in roots for r in collect(root, pattern)]
    assert (
        len(rows) == len({r["uid"] for r in rows}) == 1274
        and len({r["key"] for r in rows}) == 83
    )

    def tab(z):
        effects = []
        for a, b in read(study / "design.json")["primary"]:
            c = compare(a, b, z)
            c["changed"] = sum(r["pred"][a] != r["pred"][b] for r in z)
            effects.append(c)
        return {
            "n": len(z),
            "correct": {k: sum(r["ok"][k] for r in z) for k in ARMS},
            "effects": effects,
        }

    result = {"at": reader.now(), "complete": True, "all": tab(rows), "rows": rows}
    supported = True
    for c in result["all"]["effects"]:
        c["tested"] = supported
        supported = supported and c["net"] > 0 and c["video_bootstrap_95pp"][0] > 0
        c["supported"] = supported
    for field in ["temporal", "clock", "stage"]:
        result[field] = {
            str(x): tab([r for r in rows if r[field] == x])
            for x in sorted({r[field] for r in rows})
        }
    result["types"] = {
        t: tab([r for r in rows if t in r["types"]])
        for t in sorted({t for r in rows for t in r["types"]})
    }
    write(study / "report.json", result)
    print(result["all"])


def run(series, curve, study):
    assert reader.sha(study / "design.json") == DESIGN
    assert (
        reader.sha(study / "development_design.json")
        == "a4747c85d3b5e0e36deea01e1b14da097efcdd6378c583b103a72fbcfc4e6d9f"
    )
    cohort = read(curve / "cohort.json")
    assert cohort["source_sha"] == reader.sha(series / "lv.jsonl")
    expected = cohort["test"]
    assert len(expected) == 83 and sum(map(len, expected.values())) == 1274
    done = {}
    roots = []
    batch = 5

    def state(name, **kw):
        write(
            study / "status.json",
            {
                "state": name,
                "at": reader.now(),
                "pid": os.getpid(),
                "videos": len(done),
                "questions": sum(map(len, done.values())),
                **kw,
            },
        )

    def stop():
        if any((p / "STOP").exists() for p in [series, curve, study]):
            state("paused")
            raise SystemExit(0)

    while done != expected:
        stop()
        name = f"batch-{batch:03d}"
        src = curve / "test" / name
        if not (src / "report.json").exists():
            parent = read(curve / "status.json")
            if parent["state"] in ["failed", "complete", "paused"]:
                if (src / "report.json").exists():
                    continue
                raise RuntimeError(parent)
            os.kill(parent["pid"], 0)
            state("waiting_for_capacity", source=name)
            time.sleep(35)
            continue
        d = study / "test" / name
        state("evaluating", batch=name)
        if not d.exists():
            prepare(series, curve, study, d, [name])
        assert read(d / "protocol.json")["batches"] == [name]
        subset = {k: sorted(v) for k, v in read(d / "cases.json").items()}
        assert not set(done) & set(subset) and all(
            expected[k] == v for k, v in subset.items()
        )
        if not (d / "control").exists():
            with (d / "supervise.log").open("x") as log:
                subprocess.run(
                    [
                        sys.executable,
                        d / "runtime" / ENTRY,
                        "supervise",
                        "--gpu",
                        "0123",
                        "--out",
                        d,
                    ],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        while True:
            v = read(d / "control/queue_status.json")
            if v["state"] == "complete":
                break
            if v["state"] == "failed":
                raise RuntimeError(v)
            os.kill(v["controller_pid"], 0)
            time.sleep(20)
        done.update(subset)
        roots.append(d)
        batch += 1
    report(study, roots)
    state("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in ["series", "curve", "study"]:
        p.add_argument("--" + f, required=True, type=Path)
    a = p.parse_args()
    study = a.study.resolve()
    with (study / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(a.series.resolve(), a.curve.resolve(), study)
        except Exception:
            write(
                study / "status.json",
                {
                    "at": reader.now(),
                    "state": "failed",
                    "error": traceback.format_exc(),
                },
            )
            raise
