"""Precommit the video split and consume only completed baseline batches 005+."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.report_capacity_curve import report
from script.run_capacity_curve import DESIGN_SHA, ENTRY, prepare, read, reader, write


def cohort(series, study):
    if reader.sha(study / "design.json") != DESIGN_SHA:
        raise ValueError("design")
    all_rows = {
        q["key"]: sorted(str(r["uid"]) for r in q["qa"])
        for q in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    excluded = {}
    for i in range(1, 5):
        batch = f"batch-{i:03d}"
        p = series / "qa" / batch
        for video, qs in read(p / "queries.json").items():
            assert video not in excluded and sorted(qs) == all_rows[video]
            excluded[video] = batch
    keep = {key: v for key, v in all_rows.items() if key not in excluded}
    assert (
        len(all_rows) == 103
        and len(keep) == 83
        and sum(map(len, keep.values())) == 1274
    )
    spec = {
        "source_sha": reader.sha(series / "lv.jsonl"),
        "design_sha": DESIGN_SHA,
        "excluded": excluded,
        "test": keep,
    }
    path = study / "cohort.json"
    if not path.exists():
        write(path, spec)
    if read(path) != spec:
        raise ValueError("cohort changed")
    return keep


def controller(series, study):
    expected = cohort(series, study)
    done = {}
    runs = []
    test = study / "test"
    test.mkdir(exist_ok=True)

    def state(name, **kw):
        write(
            study / "status.json",
            {
                "at": reader.now(),
                "pid": os.getpid(),
                "state": name,
                "videos": len(done),
                "questions": sum(map(len, done.values())),
                **kw,
            },
        )

    def pause():
        if any((r / "STOP").exists() for r in (series, study)):
            state("paused")
            raise SystemExit(0)

    def invoke(root, cmd):
        args = [sys.executable, str(root / "runtime" / ENTRY), cmd, "--out", str(root)]
        if cmd == "supervise":
            args += ["--gpu", "0123"]
        with (root / f"{cmd}.log").open("a") as log:
            subprocess.run(
                args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
            )

    while done != expected:
        pause()
        batch = f"batch-{5 + len(runs):03d}"
        src = series / "qa" / batch
        if not (src / "report.json").exists():
            parent = read(series / "long_status.json")
            if parent["status"] in ["complete", "missing_data", "failed"]:
                if (src / "report.json").exists():
                    continue
                raise RuntimeError(("baseline incomplete", batch, parent))
            os.kill(parent["controller"], 0)
            state("waiting_for_baseline", batch=batch)
            time.sleep(45)
            continue
        qs = read(src / "queries.json")
        subset = {key: sorted(v) for key, v in qs.items()}
        if set(done) & set(subset) or any(
            expected[key] != v for key, v in subset.items()
        ):
            raise ValueError(batch)
        dest = test / batch
        if not dest.exists():
            state("preparing", batch=batch)
            prepare(series, study, dest, [batch])
        spec = read(dest / "protocol.json")
        if (
            spec["batches"] != [batch]
            or set(spec["videos"]) != set(qs)
            or spec["reuse"]
            or spec["design_sha"] != DESIGN_SHA
        ):
            raise RuntimeError("inconsistent submission")
        pause()
        state("evaluating", batch=batch)
        if not (dest / "control").exists():
            invoke(dest, "supervise")
        while True:
            status = read(dest / "control/queue_status.json")
            if status["state"] == "complete":
                break
            if status["state"] == "failed":
                raise RuntimeError(status)
            os.kill(status["controller_pid"], 0)
            time.sleep(20)
        if not (dest / "report.json").exists():
            invoke(dest, "report")
        if not read(dest / "report.json")["complete"]:
            raise ValueError(batch)
        runs.append(dest)
        done.update(subset)
    value = report(runs)
    assert value["all"]["videos"] == 83 and value["all"]["questions"] == 1274
    primary = read(study / "design.json")["primary"]
    rows = [c for c in value["all"]["comparisons"] if [c["arm"], c["ref"]] in primary]
    assert len(rows) == 2 and all(c["n"] == 1274 for c in rows)
    value["meets_both"] = all(
        c["net"] > 0 and c["video_bootstrap_95pp"][0] > 0 for c in rows
    )
    write(study / "test_report.json", value)
    state("complete", meets_both=value["meets_both"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    a = p.parse_args()
    folder = a.study.resolve()
    with (folder / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            controller(a.series.resolve(), folder)
        except Exception:
            write(
                folder / "status.json",
                {
                    "at": reader.now(),
                    "state": "failed",
                    "error": traceback.format_exc(),
                },
            )
            raise
