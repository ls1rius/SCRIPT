"""Run at most one subsequent reader ahead. The existing controller alone publishes reports."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_long_reader import ENTRY, read, reader, write


def select_next(records, batches):
    used = set()
    for keys in batches:
        if (
            used.intersection(keys)
            or len(keys) != len(set(keys))
            or not set(keys) <= set(records)
        ):
            raise ValueError("overlap or unexpected source")
        used.update(keys)
    result = []
    for k in sorted(set(records) - used):
        result.append(k)
        if sum(records[x] for x in result) >= 96:
            break
    return result


def window(series):
    p = read(series / "long_status.json")
    if p["status"] in ["complete", "missing_data", "failed", "paused"]:
        return "terminal"
    os.kill(p["controller"], 0)
    if p["status"] != "evaluating":
        return None
    current = Path(p["experiment"])
    if current.parent != series / "qa":
        raise ValueError(current)
    state = current / "control/queue_status.json"
    if not state.exists():
        return None
    v = read(state)
    if v["state"] != "running":
        return None
    progress = current / "shards/s0/progress.json"
    if not progress.exists():
        return None
    z = read(progress)
    if z["planned"] - z["completed"] < 16:
        return None
    os.kill(v["worker_pid"], 0)
    return current


def loop(series):
    assert read(series / "packing.json")["missing"] == []
    store = series / "qa"
    records = {
        r["key"]: len(r["qa"])
        for r in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    assert len(records) == 103 and sum(records.values()) == 1549

    def status(state, **kw):
        write(
            series / "prefetch.json",
            {"pid": os.getpid(), "at": reader.now(), "state": state, **kw},
        )

    status("waiting")
    while not any((series / name).exists() for name in ("STOP", "STOP_PREFETCH")):
        current = window(series)
        if current == "terminal":
            break
        if current is None:
            time.sleep(12)
            continue
        i = int(current.name.split("-")[-1])
        out = store / f"batch-{i + 1:03d}"
        if out.exists():
            time.sleep(12)
            continue
        dirs = sorted(store.glob("batch-*"))
        if dirs != [store / f"batch-{j:03d}" for j in range(1, i + 1)]:
            raise ValueError("unexpected batch layout")
        keys = select_next(records, [read(d / "protocol.json")["keys"] for d in dirs])
        if not keys:
            break
        # Prepare with the exact runtime frozen by the main process, outside its glob.
        stage = store / (".stage-" + out.name)
        status("preparing", parent=current.name, next_batch=out.name)
        code = "from pathlib import Path;import sys,json;from script.run_long_reader import prepare;prepare(Path(sys.argv[1]),json.loads(sys.argv[2]),Path(sys.argv[3]))"
        subprocess.run(
            [sys.executable, "-c", code, str(series), json.dumps(keys), str(stage)],
            cwd=current / "runtime",
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
        )
        reader.clean.verify(stage)
        spec = read(stage / "protocol.json")
        assert spec["keys"] == keys and spec["questions"] == sum(
            records[k] for k in keys
        )
        assert reader.sha(stage / "runtime" / ENTRY) == reader.sha(
            current / "runtime" / ENTRY
        )
        if (
            out.exists()
            or window(series) != current
            or any((series / s).exists() for s in ["STOP", "STOP_PREFETCH"])
        ):
            status("deferred", staging=str(stage))
            return
        stage.rename(out)
        status(
            "supervising",
            parent=current.name,
            next_batch=out.name,
            questions=spec["questions"],
        )
        with (out / "supervise.log").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(out / "runtime" / ENTRY),
                    "supervise",
                    "--out",
                    str(out),
                    "--gpu",
                    "0123",
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        assert read(out / "control/queue_status.json")["state"] == "complete"
        status("waiting", last_batch=out.name)
    status("finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", required=True, type=Path)
    root = p.parse_args().series.resolve()
    with (root / "prefetch.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_NB | fcntl.LOCK_EX)
        loop(root)
