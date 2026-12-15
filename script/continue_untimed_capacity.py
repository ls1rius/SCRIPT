"""Test storage and matching without printed times. Use no interim order predictions."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.audit_order_readers import sign_flip
from script.continue_lv_order_transfer import inputs as order_inputs
from script.report_long_memory import compare
from script.run_lv_order import ENTRY, bank, read, reader, write
from script_core.order_cross import presentations, video_interval

DESIGN = "5f340f06aac7a890285510fb128e8b17d852cfbb4f8bdde3461ceec293d6f811"


def inputs(series, curve, batches):
    obj = order_inputs(series, curve, batches)
    for batch in batches:
        parent = curve / "test" / batch
        old = read(parent / "cases.json")
        for key, qs in old.items():
            path = parent / "states" / key / "compressed.bin"
            with path.open("rb") as f:
                n = int.from_bytes(f.read(4), "little")
            sim = read(series / "qa" / batch / "shards/s0" / (key + ".retrieval.json"))
            matched = {u: q["selections"]["k192"] for u, q in qs.items()}
            views = presentations(key, n, bank(path), sim, matched)
            for uid, q in qs.items():
                v = views[uid]
                assert (
                    v["selections"]["small"] == q["selections"]["k16"]
                    and v["selections"]["rotated"] == q["selections"]["rotated"]
                )
                obj["cases"][key][uid] = {
                    "prompt": q["prompt"],
                    "selections": {
                        k: v["selections"][k] for k in ["high16", "small", "rotated"]
                    },
                    "presentation": {
                        k: v["presentation"][k] for k in ["small", "rotated"]
                    },
                }
    return obj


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


def collect(d, order, registry):
    reader.clean.verify(d)
    plan = read(d / "protocol.json")
    (batch,) = plan["batches"]
    assert (
        reader.sha(d / "design.json") == DESIGN
        and read(d / "control/queue_status.json")["state"] == "complete"
    )
    curve = Path(plan["curve"])
    obj = inputs(Path(plan["series"]), curve, [batch])
    for k, x in obj.items():
        assert read(d / (k + ".json")) == x
    reference = order / "test" / batch
    reader.clean.verify(reference)
    previous = read(reference / "cases.json")
    assert read(reference / "evaluation.json") == obj["evaluation"]
    rows = []
    for key, qs in obj["cases"].items():
        for uid, q in qs.items():
            ref = previous[key][uid]
            assert (
                q["prompt"] == ref["prompt"]
                and ref["presentation"]["natural"] == q["selections"]["high16"]
            )
            scores = read(d / "shards/s0" / (uid + ".json"))
            assert list(scores) == ["high16", "small", "rotated"]
            matched = read(reference / "shards/s0" / (uid + ".json"))["natural"]
            timed = read(curve / "test" / batch / "shards/s0" / (uid + ".json"))
            pred = {}
            for k, tag, label in [
                ("matched", "high16", "k192"),
                ("small", "small", "k16"),
                ("rotated", "rotated", "rotated"),
            ]:
                v = matched if k == "matched" else scores[k]
                y = timed[label]
                assert (
                    v["times"]
                    == v["presentation"]
                    == q["selections"][tag]
                    == y["times"]
                )
                assert (
                    v["untimed"]
                    and v["tokens"] == matched["tokens"]
                    and v["image_tokens"] == y["image_tokens"] == 1344
                )
                for name, s in [(k, v), ("timed_" + k, y)]:
                    assert np.isfinite(s["raw"]).all() and len(s["raw"]) == 4
                    pred[name] = "ABCD"[np.argmax(s["raw"])]
            np.testing.assert_allclose(
                scores["high16"]["raw"], timed["k192"]["raw"], rtol=0, atol=0.05
            )
            old = registry[uid]
            assert (
                old["key"] == key
                and pred["matched"] == old["pred"]["natural"]
                and pred["timed_matched"] == old["pred"]["high16"]
            )
            ok = {
                k: letter == obj["evaluation"][uid]["answer"]
                for k, letter in pred.items()
            }
            rows.append(
                {"key": key, "uid": uid, "ok": ok, "pred": pred, "stage": old["stage"]}
            )
    return rows


def report(study, order, roots):
    assert read(order / "status.json")["state"] == "complete"
    r = read(order / "report.json")
    assert r["complete"]
    registry = {x["uid"]: x for x in r["rows"]}
    rows = [x for d in roots for x in collect(d, order, registry)]
    assert (
        len(rows) == len({r["uid"] for r in rows}) == len(registry) == 1274
        and len({r["key"] for r in rows}) == 83
    )

    def counts(z):
        return {
            "n": len(z),
            "correct": {k: sum(r["ok"][k] for r in z) for k in rows[0]["ok"]},
        }

    summary = counts(rows)
    summary["comparisons"] = []
    summary["timing_interactions"] = {}
    for a, b in read(study / "design.json")["primary"]:
        c = compare(a, b, rows)
        diff = np.array([int(r["ok"][a]) - int(r["ok"][b]) for r in rows])
        keys = [r["key"] for r in rows]
        v = video_interval(keys, diff)
        c["sign_flip_p"] = sign_flip(np.array(list(v["per_video_sum"].values()), int))
        c["changed"] = sum(r["pred"][a] != r["pred"][b] for r in rows)
        summary["comparisons"].append(c)
        earlier = [
            int(r["ok"]["timed_" + a]) - int(r["ok"]["timed_" + b]) for r in rows
        ]
        summary["timing_interactions"][b] = video_interval(keys, diff - earlier)
    summary["supported"] = all(
        c["net"] > 0 and c["video_bootstrap_95pp"][0] > 0
        for c in summary["comparisons"]
    )
    by_stage = {
        k: counts([r for r in rows if r["stage"] == k])
        for k in sorted({r["stage"] for r in rows})
    }
    write(
        study / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "all": summary,
            "stage": by_stage,
            "rows": rows,
        },
    )
    print(summary["comparisons"])


def run(series, curve, order, study):
    assert reader.sha(study / "design.json") == DESIGN
    assert read(study / "development.json")["supports_capacity_transfer"]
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
        if any((p / "STOP").exists() for p in [series, curve, order, study]):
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
    while True:
        stop()
        status = read(order / "status.json")
        if status["state"] == "complete":
            break
        if status["state"] in ["paused", "failed"]:
            raise RuntimeError(status)
        try:
            os.kill(status["pid"], 0)
        except ProcessLookupError:
            if read(order / "status.json")["state"] == "complete":
                break
            raise
        state("waiting_for_order")
        time.sleep(35)
    report(study, order, roots)
    state("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in ["series", "curve", "order", "study"]:
        p.add_argument("--" + f, required=True, type=Path)
    a = p.parse_args()
    study = a.study.resolve()
    with (study / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(a.series.resolve(), a.curve.resolve(), a.order.resolve(), study)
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
