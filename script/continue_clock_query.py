"""Wait for complete direct-score anchors before issuing any natural-clock follow-up."""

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
from script.run_clock_query import ENTRY, cohort, prepare, read, reader, report, write


def run(series, curve, study, direct, replica):
    sets = cohort(series, curve, study)

    def state(name, **kwargs):
        write(
            study / "status.json",
            {"state": name, "at": reader.now(), "pid": os.getpid(), **kwargs},
        )

    def stop():
        if any((p / "STOP").exists() for p in [series, curve, study]):
            state("paused")
            raise SystemExit(0)

    def wait_for(src, parent):
        while not (src / "report.json").exists():
            stop()
            status = read(parent)
            if status["state"] in ["failed", "complete", "paused"]:
                if (src / "report.json").exists():
                    break
                raise RuntimeError((src, status))
            os.kill(status["pid"], 0)
            state("waiting", source=str(src))
            time.sleep(30)
        assert read(src / "report.json")["complete"]

    def evaluate(part, dest, keys, sources):
        stop()
        state("preparing", destination=str(dest))
        if not dest.exists():
            prepare(series, study, dest, keys, sources, part)
        assert {k: list(q) for k, q in read(dest / "cases.json").items()} == keys
        assert read(dest / "protocol.json")["part"] == part
        state("evaluating", destination=str(dest))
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
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                    check=True,
                )
        while True:
            status = read(dest / "control/queue_status.json")
            if status["state"] == "complete":
                break
            if status["state"] == "failed":
                raise RuntimeError(status)
            os.kill(status["controller_pid"], 0)
            time.sleep(15)
        value = report([dest])
        assert value["questions"] == sum(map(len, keys.values()))
        write(dest / "report.json", value)

    wait_for(replica, series / "direct_status.json")
    dev = sets["dev"]
    sources = {}
    for i in range(1, 5):
        base = series / "qa" / f"batch-{i:03d}"
        for key in read(base / "queries.json"):
            if key in dev:
                sources[key] = (base, direct if i <= 2 else replica)
    assert sources.keys() == dev.keys()
    evaluate("dev", study / "dev", dev, sources)

    groups = sets["test"]
    sources = {}
    roots = []
    batch = 5
    done = set()
    while done != set(groups):
        name = f"batch-{batch:03d}"
        src = curve / "test" / name
        wait_for(src, curve / "status.json")
        for key in read(src / "protocol.json")["videos"]:
            if key in groups:
                assert key not in sources and key not in done
                sources[key] = (series / "qa" / name, src)
        if sum(len(groups[k]) for k in sources) >= 48 or set(sources) | done == set(
            groups
        ):
            dest = study / "test" / f"part-{len(roots) + 1:02d}"
            evaluate("test", dest, {k: groups[k] for k in sources}, sources)
            roots.append(dest)
            done.update(sources)
            sources = {}
        batch += 1
    value = report(roots)
    assert value["questions"] == 178 and value["videos"] == 59
    value["meets_both"] = all(
        r["net"] > 0 and r["video_bootstrap_95pp"][0] > 0
        for r in value["comparisons"][:2]
    )
    write(study / "test_report.json", value)
    state("complete", meets_both=value["meets_both"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    params = ["series", "curve", "study", "direct", "replica"]
    for name in params:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    with (a.study / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(*(getattr(a, name).resolve() for name in params))
        except Exception:
            write(
                a.study / "status.json",
                {
                    "at": reader.now(),
                    "state": "failed",
                    "error": traceback.format_exc(),
                },
            )
            raise
