"""Read verified transition archives as they become available. One shared lease at a time."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_long_memory import compare
from script.run_transition_reader import (
    DESIGN,
    ENTRY,
    MODES,
    PAIRS,
    payload,
    prepare,
    read,
    reader,
    top16,
    write,
)
from script_core.long_memory import load


def aggregate(roots):
    rows = []
    shifts = {m: [] for m in MODES}
    keys = set()
    uids = set()
    for out in roots:
        spec = read(out / "protocol.json")
        assert reader.sha(out / "design.json") == spec["design_sha"] == DESIGN
        labels = read(out / "evaluation.json")
        folder = out / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        for key, qs in read(out / "queries.json").items():
            assert key not in keys
            keys.add(key)
            archive = read(folder / f"{key}.retrieval.json")
            assert archive["uids"] == list(qs)
            banks = archive["banks"]
            for arm in MODES:
                _, times, _ = load(payload(out, key, arm), True)
                assert len(times) == 192 and times == banks[arm]["times"]
                assert (
                    np.shape(banks[arm]["scores"]) == (len(qs), 192)
                    and np.isfinite(banks[arm]["scores"]).all()
                )
                shifts[arm].extend(np.subtract(times, banks["first"]["times"]).tolist())
            for i, uid in enumerate(qs):
                assert uid not in uids and labels[uid]["video"] == key
                uids.add(uid)
                res = read(folder / f"{uid}.json")
                bounds = labels[uid]["bounds"]
                row = {
                    "uid": uid,
                    "key": key,
                    "ok": {},
                    "stored": {},
                    "shown": {},
                    "bounds": bounds,
                }
                for arm in MODES:
                    t = banks[arm]["times"]
                    chosen = top16(t, banks[arm]["scores"][i], range(192))
                    r = res[arm]
                    assert (
                        r["times"] == chosen
                        and r["image_tokens"] == 1344
                        and len(r["raw"]) == 4
                        and np.isfinite(r["raw"]).all()
                    )
                    row["ok"][arm] = (
                        "ABCD"[np.argmax(r["raw"])] == labels[uid]["answer"]
                    )
                    if bounds:
                        for name, ts in [("stored", t), ("shown", chosen)]:
                            row[name][arm] = any(bounds[0] <= s < bounds[1] for s in ts)
                rows.append(row)

    def summarize(items):
        return {
            "n": len(items),
            "annotated": sum(bool(r["bounds"]) for r in items),
            "metrics": {
                m: {
                    s: sum(r[s].get(m, False) for r in items)
                    for s in ["ok", "stored", "shown"]
                }
                for m in MODES
            },
            "paired": [compare(a, b, items) for a, b in PAIRS],
        }

    return {
        "at": reader.now(),
        "videos": sorted(keys),
        "all": summarize(rows),
        "short_windows": summarize(
            [r for r in rows if r["bounds"] and r["bounds"][1] - r["bounds"][0] <= 60]
        ),
        "shift": {
            m: {
                "mean_seconds": float(np.mean(v)),
                "fraction_changed": float(np.mean(np.array(v) != 0)),
            }
            for m, v in shifts.items()
        },
        "rows": rows,
    }


def run(series, study):
    assert reader.sha(study / "design.json") == DESIGN
    members = read(series / "members.json")
    pending = set(read(study / "design.json")["archives"])
    assert len(set().union(*(set(members[b]) for b in pending))) == 46
    excluded = []
    roots = []

    def state(name, **kw):
        write(
            study / "status.json",
            {
                "at": reader.now(),
                "state": name,
                "pending": sorted(pending),
                "done": [r.name for r in roots],
                "pid": os.getpid(),
                **kw,
            },
        )

    while pending:
        if any((d / "STOP").exists() for d in (study, series)):
            state("paused")
            return
        status = read(study / "capture_status.json")
        if status["issues"]:
            raise RuntimeError(status["issues"])
        ready = [
            b
            for b in sorted(pending)
            if (series / f"packed-{b}.json").exists()
            and (study / f"packed-{b}.json").exists()
        ]
        if not ready:
            state("waiting")
            time.sleep(30)
            continue
        b = ready[0]
        keys = []
        for k in members[b]:
            meta = read(study / "states" / k / "meta.json")
            assert meta["short"] == (meta["samples"] < 769)
            if meta["short"]:
                excluded.append(k)
            else:
                keys.append(k)
        if keys:
            dest = study / "qa" / b
            state("preparing", batch=b)
            if not dest.exists():
                prepare(series, study, keys, dest)
            spec = read(dest / "protocol.json")
            assert spec["keys"] == keys and spec["design_sha"] == DESIGN
            state("evaluating", batch=b)
            if not (dest / "control").exists():
                with (dest / "supervise.log").open("a") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            str(dest / "runtime" / ENTRY),
                            "supervise",
                            "--gpu",
                            "0123",
                            "--out",
                            str(dest),
                        ],
                        cwd=ROOT,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            while True:
                s = read(dest / "control/queue_status.json")
                if s["state"] == "complete":
                    break
                if s["state"] == "failed":
                    raise RuntimeError(s)
                os.kill(s["controller_pid"], 0)
                time.sleep(15)
            report = aggregate([dest])
            assert report["all"]["n"] == spec["questions"]
            write(dest / "report.json", report)
            roots.append(dest)
        pending.remove(b)
    report = aggregate(roots)
    assert len(report["videos"]) + len(excluded) == 46
    primary = report["all"]["paired"][:2]
    report["excluded_short"] = excluded
    report["meets_both"] = all(
        x["net"] > 0 and x["video_bootstrap_95pp"] and x["video_bootstrap_95pp"][0] > 0
        for x in primary
    )
    write(study / "report.json", report)
    state("complete", questions=report["all"]["n"], meets_both=report["meets_both"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    a = p.parse_args()
    with (a.study / "reader.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(a.series.resolve(), a.study.resolve())
        except Exception:
            write(
                a.study / "status.json",
                {
                    "state": "failed",
                    "at": reader.now(),
                    "error": traceback.format_exc(),
                },
            )
            raise
