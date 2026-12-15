"""Run the already-specified direct scoring intervention on two later batches."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_long_readout import ENTRY, prepare, read, reader, write

BATCHES = ["batch-003", "batch-004"]


def run(series, dev, out):
    def update(state, **data):
        write(
            series / "direct_status.json",
            {"at": reader.now(), "state": state, "pid": os.getpid(), **data},
        )

    def stop():
        if (series / "STOP").exists():
            update("paused")
            raise SystemExit(0)

    plan = series / "direct_replication.json"
    spec = {
        "development": str(dev),
        "batches": BATCHES,
        "out": str(out),
        "primary": "Accuracy of direct strat vs prefix strat on both batches combined. Pair by question and bootstrap by whole video. Report effect and 95% CI once. Same procedures, regardless of dev results.",
        "secondary": "Inspect letter counts, median raw probability mass and direct strat vs direct compressed and text.",
    }
    if not plan.exists():
        write(plan, {"at": reader.now(), **spec})
    if not all(read(plan)[k] == v for k, v in spec.items()):
        raise ValueError("plan has changed")
    while True:
        stop()
        paths = [dev, *[series / "qa" / k for k in BATCHES]]
        pending = []
        for p in paths:
            if (p / "report.json").exists():
                assert read(p / "report.json")["complete"]
                continue
            pending.append(p.name)
            status = p / "control/queue_status.json"
            if status.exists() and read(status)["state"] == "failed":
                raise RuntimeError(str(p))
        if not pending:
            break
        if read(series / "long_status.json")["status"] == "failed":
            raise RuntimeError("inspect main controller")
        update("waiting", pending=pending)
        time.sleep(45)
    if not out.exists():
        dev_keys = set(read(dev / "queries.json"))
        for batch in BATCHES:
            keys = set(read(series / "qa" / batch / "queries.json"))
            assert not keys & dev_keys
        assert reader.sha(ROOT / ENTRY) == reader.sha(dev / "runtime" / ENTRY)
        prepare(series, BATCHES, out)
    if read(out / "protocol.json")["batches"] != BATCHES:
        raise ValueError("unexpected batches")

    def invoke(cmd):
        args = [sys.executable, str(out / "runtime" / ENTRY), cmd, "--out", str(out)]
        if cmd == "supervise":
            args += ["--gpu", "0123"]
        with (out / f"{cmd}.log").open("a") as log:
            subprocess.run(
                args, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )

    stop()
    update("evaluating")
    if not (out / "control").exists():
        invoke("supervise")
    while True:
        state = read(out / "control/queue_status.json")
        if state["state"] == "complete":
            break
        if state["state"] == "failed":
            raise RuntimeError(state)
        os.kill(state["controller_pid"], 0)
        time.sleep(15)
    if not (out / "report.json").exists():
        invoke("report")
    stats = read(out / "report.json")
    update(
        "complete",
        primary=next(
            r
            for r in stats["comparisons"]
            if r["arm"] == "direct_strat" and r["ref"] == "prior_strat"
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ["series", "development", "out"]:
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    series = a.series.resolve()
    with (series / "direct.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(series, a.development.resolve(), a.out.resolve())
        except Exception:
            write(
                series / "direct_status.json",
                {
                    "at": reader.now(),
                    "state": "failed",
                    "reason": traceback.format_exc(),
                },
            )
            raise
